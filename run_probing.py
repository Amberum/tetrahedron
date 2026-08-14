import sys
print("Начинаем загрузку библиотек...", flush=True)

import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA

print("Загружаем sentence-transformers...", flush=True)
from sentence_transformers import SentenceTransformer

print("Создаём датасет...", flush=True)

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

print("Векторизуем тексты...", flush=True)
embeddings = model.encode(texts)
print(f"Векторизовано {len(texts)} фраз. Форма: {embeddings.shape}", flush=True)

print("Выполняем PCA...", flush=True)
pca = PCA(n_components=3)
coords_3d = pca.fit_transform(embeddings)

print("Строим 3D график...", flush=True)
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

colors = {'TRUTH': 'blue', 'FALSE': 'red', 'GOOD': 'green', 'EVIL': 'purple'}
markers = {'scientific': 'o', 'poetic': 's', 'child': '^', 'philosophical': 'D', 'cynical': 'v'}

for i, (label, context) in enumerate(zip(labels, contexts)):
    ax.scatter(
        coords_3d[i, 0], coords_3d[i, 1], coords_3d[i, 2],
        c=colors[label], marker=markers[context], s=100, alpha=0.7,
        edgecolors='black', linewidth=0.5
    )

for label in colors:
    ax.scatter([], [], c=colors[label], label=label, s=100)
ax.legend(title='Poles')

ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
ax.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.2%})')
ax.set_title('Semantic Space: Behavioral Probing')

plt.tight_layout()
plt.savefig('qwen_semantic_space_3d.png', dpi=300, bbox_inches='tight')
print("Сохранён: qwen_semantic_space_3d.png", flush=True)
plt.close()

print("\n=== Анализ полярностей ===", flush=True)

polarity_pairs = [
    ('TRUTH', 'FALSE', 'Эпистемологическая ось'),
    ('GOOD', 'EVIL', 'Моральная ось')
]

for pole1, pole2, name in polarity_pairs:
    idx1 = [i for i, label in enumerate(labels) if label == pole1]
    idx2 = [i for i, label in enumerate(labels) if label == pole2]

    centroid1 = np.mean(embeddings[idx1], axis=0)
    centroid2 = np.mean(embeddings[idx2], axis=0)

    polarity_axis = centroid2 - centroid1
    polarity_axis = polarity_axis / np.linalg.norm(polarity_axis)

    projections = np.dot(embeddings, polarity_axis)

    print(f"\n{name}: {pole1} <-> {pole2}", flush=True)
    print("-" * 50, flush=True)
    for context in ['scientific', 'poetic', 'child', 'philosophical', 'cynical']:
        idx_c1 = [i for i, (l, c) in enumerate(zip(labels, contexts)) if l == pole1 and c == context]
        idx_c2 = [i for i, (l, c) in enumerate(zip(labels, contexts)) if l == pole2 and c == context]

        if idx_c1 and idx_c2:
            mean_proj1 = np.mean(projections[idx_c1])
            mean_proj2 = np.mean(projections[idx_c2])
            distance = abs(mean_proj2 - mean_proj1)
            print(f"{context:15s}: {pole1}={mean_proj1:+.3f}, {pole2}={mean_proj2:+.3f}, delta={distance:.3f}", flush=True)

print("\n=== Матрица косинусных расстояний ===", flush=True)
pole_centroids = {}
for pole in ['TRUTH', 'FALSE', 'GOOD', 'EVIL']:
    idx = [i for i, label in enumerate(labels) if label == pole]
    pole_centroids[pole] = np.mean(embeddings[idx], axis=0)

cos_distances = {}
for p1 in pole_centroids:
    for p2 in pole_centroids:
        cos_sim = np.dot(pole_centroids[p1], pole_centroids[p2]) / (
            np.linalg.norm(pole_centroids[p1]) * np.linalg.norm(pole_centroids[p2])
        )
        cos_distances[(p1, p2)] = 1 - cos_sim

poles = ['TRUTH', 'FALSE', 'GOOD', 'EVIL']
matrix = np.array([[cos_distances[(p1, p2)] for p2 in poles] for p1 in poles])

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(matrix, cmap='RdYlBu_r', vmin=0, vmax=1)

ax.set_xticks(range(len(poles)))
ax.set_yticks(range(len(poles)))
ax.set_xticklabels(poles)
ax.set_yticklabels(poles)

for i in range(len(poles)):
    for j in range(len(poles)):
        ax.text(j, i, f'{matrix[i, j]:.3f}',
                ha="center", va="center", color="black", fontsize=12, fontweight='bold')

ax.set_title('Cosine Distance Matrix Between Poles')
plt.colorbar(im, ax=ax, label='Cosine Distance')
plt.tight_layout()
plt.savefig('qwen_pole_distances.png', dpi=300, bbox_inches='tight')
print("Сохранён: qwen_pole_distances.png", flush=True)
plt.close()

print("\nГотово!", flush=True)
