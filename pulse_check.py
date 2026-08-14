"""
PULSE CHECK: Анализ динамики тетраэдра по слоям LLM
Исследуем "пульсацию" семантического пространства в процессе обработки

Идея: Если объём тетраэдра меняется волнообразно по слоям —
это указывает на динамическое формирование смысла.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc

# Выбор модели (начинаем с маленькой для теста)
# Если потянет — можно переключиться на Qwen2.5-3B
MODEL_OPTIONS = {
    "small": "Qwen/Qwen2.5-0.5B",    # 0.5B параметров, ~1GB VRAM
    "medium": "Qwen/Qwen2.5-1.5B",   # 1.5B параметров, ~3GB VRAM
    "large": "Qwen/Qwen2.5-3B"       # 3B параметров, ~6GB VRAM
}

# Автоматический выбор модели по доступной памяти
def select_model():
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU доступно: {gpu_memory:.1f} GB")
        if gpu_memory > 8:
            return MODEL_OPTIONS["large"]
        elif gpu_memory > 4:
            return MODEL_OPTIONS["medium"]
        else:
            return MODEL_OPTIONS["small"]
    else:
        print("GPU недоступно, используем CPU с маленькой моделью (0.5B)")
        # Для CPU используем самую маленькую модель
        return "Qwen/Qwen2.5-0.5B"

model_name = select_model()
print(f"\nВыбрана модель: {model_name}")

# Загрузка модели
print("Загрузка модели...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True,
    output_hidden_states=True
)
model.eval()
print(f"Модель загружена. Слоёв: {model.config.num_hidden_layers}")

# 4 фундаментальных полюса (английский для чистоты на LLM)
POLES_EN = ["Truth", "False", "Good", "Evil"]

# Русские варианты для сравнения
POLES_RU = ["Истина", "Ложь", "Добро", "Зло"]

# Контекстные фразы для более глубокого анализа
PHRASES = {
    "Truth": "The fundamental nature of truth is correspondence to reality.",
    "False": "Falsehood is a deviation from what is real and correct.",
    "Good": "Goodness represents moral virtue and positive value.",
    "Evil": "Evil embodies moral corruption and destructive intent."
}

def get_last_token_hidden_states(text, description=""):
    """
    Извлекает hidden states последнего токена для всех слоёв
    Возвращает numpy array формы (num_layers + 1, hidden_size)
    """
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    # hidden_states: кортеж из (num_layers + 1) тензоров
    # [batch_size, seq_len, hidden_size]
    all_layers = outputs.hidden_states

    # Берём последний токен для каждого слоя
    last_token_states = [
        layer[0, -1, :].cpu().float().numpy()
        for layer in all_layers
    ]

    # Очистка памяти
    del outputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return np.array(last_token_states)

def compute_tetrahedron_volume(v0, v1, v2, v3):
    """
    Вычисляет объём тетраэдра через Gram determinant
    V = sqrt(|det(G)|) / 6, где G = M @ M.T
    """
    mat = np.array([v1-v0, v2-v0, v3-v0])
    gram = np.dot(mat, mat.T)

    # Добавляем малую диагональ для численной устойчивости
    det = np.linalg.det(gram + np.eye(3) * 1e-8)
    volume = np.sqrt(max(0, det)) / 6.0

    return volume

def compute_edge_lengths(v0, v1, v2, v3):
    """Вычисляет длины всех 6 рёбер тетраэдра"""
    return {
        "Truth-False": np.linalg.norm(v0 - v1),
        "Truth-Good": np.linalg.norm(v0 - v2),
        "Truth-Evil": np.linalg.norm(v0 - v3),
        "False-Good": np.linalg.norm(v1 - v2),
        "False-Evil": np.linalg.norm(v1 - v3),
        "Good-Evil": np.linalg.norm(v2 - v3)
    }

# =============================================================================
# ЭКСПЕРИМЕНТ 1: Однословные полюса
# =============================================================================
print("\n" + "="*70)
print("ЭКСПЕРИМЕНТ 1: ОДНОСЛОВНЫЕ ПОЛЮСА")
print("="*70)

print("\nОбработка полюсов...")
poles_data = []
for i, pole in enumerate(POLES_EN):
    print(f"  [{i+1}/4] {pole}...", end="", flush=True)
    states = get_last_token_hidden_states(pole)
    poles_data.append(states)
    print(f" OK (shape: {states.shape})")

poles_data = np.array(poles_data)  # [4, num_layers+1, hidden_size]
num_layers = poles_data.shape[1]

# Анализ по слоям
volumes = []
edge_lengths_history = {key: [] for key in ["Truth-False", "Truth-Good", "Truth-Evil",
                                             "False-Good", "False-Evil", "Good-Evil"]}

print("\n" + "-"*70)
print("ДИНАМИКА ОБЪЁМА ТЕТРАЭДРА ПО СЛОЯМ")
print("-"*70)

for i in range(num_layers):
    v0 = poles_data[0, i]  # Truth
    v1 = poles_data[1, i]  # False
    v2 = poles_data[2, i]  # Good
    v3 = poles_data[3, i]  # Evil

    vol = compute_tetrahedron_volume(v0, v1, v2, v3)
    volumes.append(vol)

    edges = compute_edge_lengths(v0, v1, v2, v3)
    for key in edges:
        edge_lengths_history[key].append(edges[key])

    # Визуализация в консоли
    bar_length = int(min(vol * 100, 50))
    bar = "█" * bar_length
    layer_type = "Embedding" if i == 0 else f"Layer {i:2d}"
    print(f"{layer_type} | Vol = {vol:8.4f} | {bar}")

# =============================================================================
# АНАЛИЗ ПАТТЕРНОВ
# =============================================================================
print("\n" + "="*70)
print("АНАЛИЗ ПУЛЬСАЦИИ")
print("="*70)

# Вычисляем производные объёма
volume_diffs = np.diff(volumes)
volume_diffs2 = np.diff(volume_diffs)  # Вторая производная

# Подсчёт пиков и впадин
peaks = []
valleys = []
for i in range(1, len(volumes) - 1):
    if volumes[i] > volumes[i-1] and volumes[i] > volumes[i+1]:
        peaks.append((i, volumes[i]))
    elif volumes[i] < volumes[i-1] and volumes[i] < volumes[i+1]:
        valleys.append((i, volumes[i]))

print(f"\nПики объёма: {len(peaks)}")
for idx, vol in peaks[:5]:
    print(f"  Слой {idx}: {vol:.4f}")

print(f"\nВпадины объёма: {len(valleys)}")
for idx, vol in valleys[:5]:
    print(f"  Слой {idx}: {vol:.4f}")

# Тренд: растёт или падает?
trend = "растущий" if volumes[-1] > volumes[0] else "падающий"
volatility = np.std(volumes) / np.mean(volumes) if np.mean(volumes) > 0 else 0

print(f"\nОбщий тренд: {trend}")
print(f"Волатильность (CV): {volatility:.4f}")
print(f"Начальный объём (Embedding): {volumes[0]:.4f}")
print(f"Финальный объём (Last Layer): {volumes[-1]:.4f}")
print(f"Изменение: {(volumes[-1]/volumes[0] - 1)*100:+.1f}%")

# Определение типа пульсации
if len(peaks) >= 2 and len(valleys) >= 2:
    print("\n✓ ОБНАРУЖЕНА ПУЛЬСАЦИЯ: волнообразный паттерн")
    print("  Тетраэдр 'дышит' — объём осциллирует между расширением и сжатием")
elif volatility > 0.3:
    print("\n⚠ ХАОТИЧЕСКАЯ ДИНАМИКА: высокий разброс без чётких пиков")
else:
    print("\n○ МОНОТОННАЯ ДИНАМИКА: нет выраженной пульсации")

# =============================================================================
# ЭКСПЕРИМЕНТ 2: Контекстные фразы (опционально)
# =============================================================================
print("\n" + "="*70)
print("ЭКСПЕРИМЕНТ 2: КОНТЕКСТНЫЕ ФРАЗЫ")
print("="*70)

print("\nОбработка контекстных фраз...")
phrases_data = []
for i, (pole, phrase) in enumerate(PHRASES.items()):
    print(f"  [{i+1}/4] {pole}: '{phrase[:30]}...'", end="", flush=True)
    states = get_last_token_hidden_states(phrase)
    phrases_data.append(states)
    print(f" OK")

phrases_data = np.array(phrases_data)

volumes_phrases = []
for i in range(num_layers):
    v0, v1, v2, v3 = phrases_data[0, i], phrases_data[1, i], phrases_data[2, i], phrases_data[3, i]
    vol = compute_tetrahedron_volume(v0, v1, v2, v3)
    volumes_phrases.append(vol)

print("\nСравнение однословных vs контекстных фраз:")
print(f"  Финальный объём (слова): {volumes[-1]:.4f}")
print(f"  Финальный объём (фразы): {volumes_phrases[-1]:.4f}")
print(f"  Отношение: {volumes_phrases[-1]/volumes[-1]:.2f}x")

# =============================================================================
# ВИЗУАЛИЗАЦИЯ
# =============================================================================
print("\n" + "="*70)
print("СОХРАНЕНИЕ ВИЗУАЛИЗАЦИЙ")
print("="*70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# График 1: Динамика объёма
ax1 = axes[0, 0]
layers = list(range(num_layers))
ax1.plot(layers, volumes, 'b-', linewidth=2, label='Single words')
ax1.plot(layers, volumes_phrases, 'r--', linewidth=2, label='Contextual phrases')
ax1.scatter([p[0] for p in peaks], [p[1] for p in peaks], c='green', s=100, zorder=5, label='Peaks')
ax1.scatter([v[0] for v in valleys], [v[1] for v in valleys], c='red', s=100, zorder=5, label='Valleys')
ax1.set_xlabel('Layer')
ax1.set_ylabel('Tetrahedron Volume')
ax1.set_title('Volume Dynamics Across Layers')
ax1.legend()
ax1.grid(True, alpha=0.3)

# График 2: Длины рёбер по слоям
ax2 = axes[0, 1]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
for idx, (key, values) in enumerate(edge_lengths_history.items()):
    ax2.plot(layers, values, color=colors[idx], label=key, linewidth=1.5)
ax2.set_xlabel('Layer')
ax2.set_ylabel('Edge Length (L2)')
ax2.set_title('Edge Lengths Evolution')
ax2.legend(loc='best', fontsize=8)
ax2.grid(True, alpha=0.3)

# График 3: Изменение объёма (производная)
ax3 = axes[1, 0]
ax3.bar(layers[1:], volume_diffs, color=['green' if d > 0 else 'red' for d in volume_diffs])
ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax3.set_xlabel('Layer Transition')
ax3.set_ylabel('Δ Volume')
ax3.set_title('Volume Change Rate (1st Derivative)')
ax3.grid(True, alpha=0.3)

# График 4: Сводка
ax4 = axes[1, 1]
ax4.axis('off')
summary_text = f"""
РЕЗУЛЬТАТЫ АНАЛИЗА ПУЛЬСАЦИИ
{'='*40}

Модель: {model_name}
Количество слоёв: {num_layers - 1}

ДИНАМИКА ОБЪЁМА:
  Начальный: {volumes[0]:.4f}
  Финальный: {volumes[-1]:.4f}
  Изменение: {(volumes[-1]/volumes[0] - 1)*100:+.1f}%
  Волатильность: {volatility:.4f}

ПАТТЕРН:
  Пики: {len(peaks)}
  Впадины: {len(valleys)}
  Тип: {'ПУЛЬСАЦИЯ' if len(peaks) >= 2 and len(valleys) >= 2 else 'МОНОТОННЫЙ'}

КОНТЕКСТ:
  Объём (фразы) / Объём (слова): {volumes_phrases[-1]/volumes[-1]:.2f}x
"""
ax4.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
         verticalalignment='center', transform=ax4.transAxes)

plt.tight_layout()
plt.savefig('pulse_analysis.png', dpi=300, bbox_inches='tight')
print("Сохранено: pulse_analysis.png")
plt.close()

# =============================================================================
# ФИНАЛЬНЫЙ ОТЧЁТ
# =============================================================================
print("\n" + "="*70)
print("ВЕРДИКТ")
print("="*70)

if len(peaks) >= 2 and len(valleys) >= 2:
    print("""
╔═══════════════════════════════════════════════════════════════════╗
║  ✓ ОБНАРУЖЕНА ПУЛЬСАЦИЯ СЕМАНТИЧЕСКОГО ПРОСТРАНСТВА              ║
║                                                                   ║
║  Тетраэдр "дышит" по слоям: сжимается и расширяется.            ║
║  Это указывает на динамическое формирование смысла.             ║
║                                                                   ║
║  Интерпретация:                                                  ║
║    - Ранние слои: первичная категоризация (сжатие)              ║
║    - Средние слои: абстрагирование (расширение)                 ║
║    - Поздние слои: специализация (финальная структура)          ║
╚═══════════════════════════════════════════════════════════════════╝
""")
elif volatility > 0.3:
    print("⚠ Высокая волатильность, но без чётких пиков")
else:
    print("○ Монотонная динамика — пульсация не обнаружена")

print(f"\nГотово! Модель: {model_name}")
print("Файлы:")
print("  - pulse_analysis.png")
