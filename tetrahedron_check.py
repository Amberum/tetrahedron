import sys
print("Начинаем анализ тетраэдра...", flush=True)

import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer

data = {
    "TRUTH": {
        "scientific": ["эмпирическое подтверждение гипотезы через воспроизводимые эксперименты", "верифицируемое соответствие утверждения наблюдаемой реальности"],
        "poetic": ["свет, что разгоняет туман неведения", "кристалл, в котором отражается подлинная суть вещей"],
        "child": ["когда всё на самом деле так, как говорят", "правильный ответ, который знает учитель"],
        "philosophical": ["адекватное отражение бытия в сознании субъекта", "трансцендентальный идеал разума, регулирующий познание"],
        "cynical": ["удобная версия событий, которую приняли большинство", "то, что выгодно говорить в данный момент"]
    },
    "FALSE": {
        "scientific": ["утверждение, противоречащее эмпирическим данным или логической дедукции", "фальсифицированная гипотеза, опровергнутая экспериментом"],
        "poetic": ["тень, что притворяется светом", "мираж, обещающий воду в пустыне"],
        "child": ["когда обманывают или говорят неправду", "неправильный ответ на уроке"],
        "philosophical": ["заблуждение разума, принятое за достоверность", "иллюзия, маскирующаяся под истину"],
        "cynical": ["то, что говорят, когда правда неудобна", "официальная версия для наивных"]
    },
    "GOOD": {
        "scientific": ["поведение, максимизирующее коллективную приспособленность группы", "альтруистический паттерн, способствующий выживанию вида"],
        "poetic": ["тёплый свет заботы в холодном мире", "рука, протянутая в помощь тому, кто упал"],
        "child": ["когда помогаешь другим и делаешь правильные вещи", "хорошие поступки, за которые хвалят"],
        "philosophical": ["категорический императив, универсализируемый в максиму", "добродетель как середина между двумя пороками"],
        "cynical": ["то, что ожидают от тебя, чтобы ты был удобным", "социально одобряемое поведение для получения наград"]
    },
    "EVIL": {
        "scientific": ["деструктивное поведение, снижающее fitness группы", "агрессивный эгоизм, разрушающий социальные связи"],
        "poetic": ["тьма, поглощающая свет надежды", "холод, что замораживает сердца"],
        "child": ["когда делаешь плохие вещи и обижаешь других", "злые поступки, за которых наказывают"],
        "philosophical": ["отрицание морального закона в сердце", "абсолютное зло как privatio boni — отсутствие добра"],
        "cynical": ["то, что делают, когда уверены, что не накажут", "честное поведение в мире, где все лицемерят"]
    }
}

print("Загружаем модель...", flush=True)
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

texts = []
labels = []
contexts = []

for pole, context_dict in data.items():
    for context, phrases in context_dict.items():
        for phrase in phrases:
            texts.append(phrase)
            labels.append(pole)
            contexts.append(context)

embeddings = model.encode(texts)
print(f"Векторизовано {len(texts)} фраз", flush=True)

# Центроиды полюсов
poles = ['TRUTH', 'FALSE', 'GOOD', 'EVIL']
pole_centroids = {}
for pole in poles:
    idx = [i for i, label in enumerate(labels) if label == pole]
    pole_centroids[pole] = np.mean(embeddings[idx], axis=0)

# Матрица центроидов
centroid_matrix = np.array([pole_centroids[p] for p in poles])

# === АНАЛИЗ ТЕТРАЭДРА ===
print("\n" + "="*60, flush=True)
print("АНАЛИЗ ТЕТРАЭДРАЛЬНОЙ СТРУКТУРЫ", flush=True)
print("="*60, flush=True)

# 1. Расстояния между всеми парами вершин
print("\n1. Расстояния между вершинами (L2):", flush=True)
distances = {}
for i, p1 in enumerate(poles):
    for j, p2 in enumerate(poles):
        if i < j:
            d = np.linalg.norm(centroid_matrix[i] - centroid_matrix[j])
            distances[(p1, p2)] = d
            print(f"   {p1} <-> {p2}: {d:.4f}", flush=True)

# 2. Идеальный тетраэдр имеет 6 равных рёбер
print("\n2. Проверка равенства рёбер:", flush=True)
all_dists = list(distances.values())
mean_dist = np.mean(all_dists)
std_dist = np.std(all_dists)
cv = std_dist / mean_dist  # Коэффициент вариации
print(f"   Средняя длина ребра: {mean_dist:.4f}", flush=True)
print(f"   Стандартное отклонение: {std_dist:.4f}", flush=True)
print(f"   Коэффициент вариации: {cv:.4f}", flush=True)
print(f"   {'Тетраэдр: рёбра близки к равным' if cv < 0.1 else 'Рёбра НЕ равны — отклонение от идеального тетраэдра'}", flush=True)

# 3. Объём тетраэдра (через Gram determinant для nD)
print("\n3. Объём тетраэдра:", flush=True)
# Формула для n-мерного тетраэдра: V = sqrt(det(G)) / (n! * sqrt(2^n))
# где G — Gram matrix из скалярных произведений векторов рёбер
v0, v1, v2, v3 = centroid_matrix
edges = np.array([v1-v0, v2-v0, v3-v0])  # 3 вектора в 384D
G = np.dot(edges, edges.T)  # Gram matrix 3x3
gram_det = np.linalg.det(G)
volume = np.sqrt(abs(gram_det)) / 6  # Для 3D тетраэдра V = sqrt(det(G)) / 6
print(f"   Объём (384D): {volume:.6f}", flush=True)

# Для сравнения: объём идеального тетраэдра с ребром a: V = a³/(6√2) ≈ 0.1179 * a³
ideal_volume = (mean_dist**3) / (6 * np.sqrt(2))
volume_ratio = volume / ideal_volume if ideal_volume > 0 else 0
print(f"   Объём идеального тетраэдра с таким ребром: {ideal_volume:.6f}", flush=True)
print(f"   Отношение V/V_ideal: {volume_ratio:.4f}", flush=True)
print(f"   {'Объём соответствует тетраэдру' if 0.8 < volume_ratio < 1.2 else 'Объём НЕ соответствует идеальному тетраэдру'}", flush=True)

# 4. Проверка компланарности (плоскости)
print("\n4. Проверка компланарности:", flush=True)
# Если 4 точки компланарны, объём = 0
# Но мы уже в 384D, поэтому проверим через ранг матрицы
rank = np.linalg.matrix_rank(centroid_matrix)
print(f"   Ранг матрицы центроидов: {rank}", flush=True)
print(f"   {'Точки НЕ лежат в одной плоскости (rank=4)' if rank == 4 else 'Точки компланарны (rank<4)'}", flush=True)

# PCA для визуализации
print("\n5. PCA анализ:", flush=True)
pca = PCA(n_components=4)
coords_pca = pca.fit_transform(centroid_matrix)
explained = pca.explained_variance_ratio_
print(f"   PC1: {explained[0]:.2%}", flush=True)
print(f"   PC2: {explained[1]:.2%}", flush=True)
print(f"   PC3: {explained[2]:.2%}", flush=True)
print(f"   PC4: {explained[3]:.2%}", flush=True)
print(f"   Сумма 3D: {sum(explained[:3]):.2%}", flush=True)

# Проверка: если PC4 > 5%, то 4-е измерение существенно
if explained[3] > 0.05:
    print(f"   Четвёртое измерение существенно ({explained[3]:.1%}>) — структура 4D", flush=True)
else:
    print(f"   Четвёртое измерение пренебрежимо мало — структура ~3D", flush=True)

# === ВИЗУАЛИЗАЦИЯ ТЕТРАЭДРА В 3D ===
print("\n6. Строим визуализацию...", flush=True)

coords_3d = coords_pca[:, :3]

fig = plt.figure(figsize=(14, 6))

# Левый график: тетраэдр
ax1 = fig.add_subplot(121, projection='3d')

# Вершины
colors = {'TRUTH': 'blue', 'FALSE': 'red', 'GOOD': 'green', 'EVIL': 'purple'}
for i, pole in enumerate(poles):
    ax1.scatter(coords_3d[i, 0], coords_3d[i, 1], coords_3d[i, 2],
                c=colors[pole], s=200, label=pole, edgecolors='black', linewidth=2)
    ax1.text(coords_3d[i, 0], coords_3d[i, 1], coords_3d[i, 2],
             f'  {pole}', fontsize=10, fontweight='bold')

# Рёбра тетраэдра
edges = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
for i, j in edges:
    ax1.plot3D([coords_3d[i,0], coords_3d[j,0]],
               [coords_3d[i,1], coords_3d[j,1]],
               [coords_3d[i,2], coords_3d[j,2]], 'gray', alpha=0.5, linewidth=1)

# Грани (для наглядности)
faces = [[0,1,2], [0,1,3], [0,2,3], [1,2,3]]
face_colors = ['blue', 'red', 'green', 'purple']
for idx, face in enumerate(faces):
    verts = [coords_3d[face]]
    ax1.add_collection3d(Poly3DCollection(verts, alpha=0.1, facecolor=face_colors[idx], edgecolor='gray'))

ax1.set_xlabel(f'PC1 ({explained[0]:.1%})')
ax1.set_ylabel(f'PC2 ({explained[1]:.1%})')
ax1.set_zlabel(f'PC3 ({explained[2]:.1%})')
ax1.set_title('Тетраэдр полярностей\n(4 вершины, 6 рёбер, 4 грани)')
ax1.legend(loc='upper left')

# Правый график: объяснённая дисперсия
ax2 = fig.add_subplot(122)
bars = ax2.bar(['PC1', 'PC2', 'PC3', 'PC4'], explained, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
ax2.axhline(y=0.25, color='red', linestyle='--', label='Равномерное распределение (25%)')
ax2.set_ylabel('Explained Variance Ratio')
ax2.set_title('PCA: Значимость измерений')
ax2.legend()

for bar, val in zip(bars, explained):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{val:.1%}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('tetrahedron_analysis.png', dpi=300, bbox_inches='tight')
print("Сохранён: tetrahedron_analysis.png", flush=True)
plt.close()

# === ФИНАЛЬНЫЙ ВЕРДИКТ ===
print("\n" + "="*60, flush=True)
print("ВЕРДИКТ:", flush=True)
print("="*60, flush=True)

is_tetrahedron = cv < 0.15 and volume_ratio > 0.5 and rank == 4

if is_tetrahedron:
    print("СТРУКТУРА СООТВЕТСТВУЕТ ТЕТРАЭДРУ", flush=True)
    print(f"- Рёбра {'равны' if cv < 0.1 else 'почти равны'} (CV={cv:.3f})", flush=True)
    print(f"- Объём соответствует (ratio={volume_ratio:.2f})", flush=True)
    print(f"- Ранг = 4 (некомпланарны)", flush=True)
else:
    print("СТРУКТУРА ОТЛИЧАЕТСЯ ОТ ИДЕАЛЬНОГО ТЕТРАЭДРА", flush=True)
    if cv >= 0.15:
        print(f"- Рёбра НЕ равны (CV={cv:.3f})", flush=True)
    if volume_ratio <= 0.5:
        print(f"- Объём занижен (ratio={volume_ratio:.2f}) — точки 'сплюснуты'", flush=True)

print(f"\nPC4 = {explained[3]:.1%} — ", end='', flush=True)
if explained[3] > 0.1:
    print("существенное 4-е измерение", flush=True)
elif explained[3] > 0.05:
    print("заметное 4-е измерение", flush=True)
else:
    print("4-е измерение пренебрежимо мало (структура ~3D)", flush=True)

print("\nГотово!", flush=True)
