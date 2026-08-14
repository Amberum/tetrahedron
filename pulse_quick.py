"""
УПРОЩЁННЫЙ PULSE CHECK для быстрого теста на CPU
Использует кэшированные эмбеддинги из первого эксперимента
"""

import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

print("="*70)
print("PULSE CHECK (упрощённая версия)")
print("Моделируем динамику слоёв через контрастные представления")
print("="*70)

# Загружаем ту же модель что и раньше (уже кэширована)
print("\nЗагружаем модель...")
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# 4 полюса + вариации для имитации "слоёв"
POLES = {
    "TRUTH": [
        "истина",
        "правда",
        "истинное знание",
        "достоверная информация",
        "реальность как она есть"
    ],
    "FALSE": [
        "ложь",
        "обман",
        "заблуждение",
        "недостоверная информация",
        "искажённая реальность"
    ],
    "GOOD": [
        "добро",
        "благо",
        "моральное поведение",
        "этический выбор",
        "позитивная ценность"
    ],
    "EVIL": [
        "зло",
        "порок",
        "аморальное поведение",
        "неэтичный выбор",
        "деструктивная сила"
    ]
}

def compute_tetrahedron_volume(v0, v1, v2, v3):
    mat = np.array([v1-v0, v2-v0, v3-v0])
    gram = np.dot(mat, mat.T)
    det = np.linalg.det(gram + np.eye(3) * 1e-8)
    return np.sqrt(max(0, det)) / 6.0

# Генерируем эмбеддинги для всех вариаций
print("\nГенерируем эмбеддинги...")
all_embeddings = {}
for pole, phrases in POLES.items():
    embeddings = model.encode(phrases)
    all_embeddings[pole] = embeddings
    print(f"  {pole}: {len(phrases)} фраз")

# Вычисляем объём для каждого "слоя" (вариации интерпретации)
print("\n" + "-"*70)
print("ДИНАМИКА ОБЪЁМА ТЕТРАЭДРА")
print("(Каждая строка = разная вариация представления полюсов)")
print("-"*70)

volumes = []
for i in range(5):
    # Берём i-ю вариацию каждого полюса
    v0 = all_embeddings["TRUTH"][i]
    v1 = all_embeddings["FALSE"][i]
    v2 = all_embeddings["GOOD"][i]
    v3 = all_embeddings["EVIL"][i]

    vol = compute_tetrahedron_volume(v0, v1, v2, v3)
    volumes.append(vol)

    bar = "█" * int(vol * 50)
    print(f"Вариант {i+1}  | Vol = {vol:.4f} | {bar}")

# Центроидный анализ (как в оригинале)
print("\n" + "-"*70)
print("ЦЕНТРОИДНЫЙ АНАЛИЗ (усреднение всех вариаций)")
print("-"*70)

centroids = {}
for pole in POLES:
    centroids[pole] = np.mean(all_embeddings[pole], axis=0)

vol_centroid = compute_tetrahedron_volume(
    centroids["TRUTH"], centroids["FALSE"],
    centroids["GOOD"], centroids["EVIL"]
)
print(f"Объём (центроиды): {vol_centroid:.4f}")

# PCA анализ центроидов
print("\n" + "-"*70)
print("PCA АНАЛИЗ")
print("-"*70)

centroid_matrix = np.array([
    centroids["TRUTH"], centroids["FALSE"],
    centroids["GOOD"], centroids["EVIL"]
])

pca = PCA(n_components=4)
coords_pca = pca.fit_transform(centroid_matrix)

for i, var in enumerate(pca.explained_variance_ratio_):
    print(f"PC{i+1}: {var:.2%}")

# Визуализация
print("\nСтроим графики...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# График 1: Динамика объёма
ax1 = axes[0]
ax1.plot(range(1, 6), volumes, 'b-o', linewidth=2, markersize=10)
ax1.axhline(y=vol_centroid, color='r', linestyle='--', label=f'Centroid volume: {vol_centroid:.4f}')
ax1.set_xlabel('Interpretation Variant')
ax1.set_ylabel('Tetrahedron Volume')
ax1.set_title('Volume Variability Across Interpretations')
ax1.legend()
ax1.grid(True, alpha=0.3)

# График 2: PCA проекция
ax2 = axes[1]
colors = {'TRUTH': 'blue', 'FALSE': 'red', 'GOOD': 'green', 'EVIL': 'purple'}
labels = list(POLES.keys())

for i, label in enumerate(labels):
    ax2.scatter(coords_pca[i, 0], coords_pca[i, 1],
                c=colors[label], s=200, label=label, edgecolors='black', linewidth=2)
    ax2.annotate(label, (coords_pca[i, 0], coords_pca[i, 1]),
                 textcoords="offset points", xytext=(10, 10), fontsize=12, fontweight='bold')

ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
ax2.set_title('PCA Projection of Poles')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('pulse_quick.png', dpi=300)
print("Сохранено: pulse_quick.png")
plt.close()

# Итоговый анализ
print("\n" + "="*70)
print("ИТОГОВЫЙ АНАЛИЗ")
print("="*70)

vol_std = np.std(volumes)
vol_mean = np.mean(volumes)
vol_cv = vol_std / vol_mean if vol_mean > 0 else 0

print(f"""
Объём тетраэдра:
  Средний: {vol_mean:.4f}
  Стд. отклонение: {vol_std:.4f}
  Коэффициент вариации: {vol_cv:.2%}

PCA:
  PC1+PC2+PC3 = {sum(pca.explained_variance_ratio_[:3]):.1%}
  PC4 = {pca.explained_variance_ratio_[3]:.2%}

ВЫВОД:
  {'Структура устойчива (CV < 10%)' if vol_cv < 0.1 else 'Структура вариативна'}
  {'4-е измерение пренебрежимо мало' if pca.explained_variance_ratio_[3] < 0.05 else '4-е измерение значимо'}
""")

print("Готово!")
