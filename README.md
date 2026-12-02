# Classification d'images satellite — EuroSAT

Projet de deep learning (PyTorch) : classification des 27 000 images RGB 64×64 du dataset [EuroSAT](https://github.com/phelber/EuroSAT) en 10 classes d'occupation du sol.

## Notebooks (à lancer dans l'ordre)

| # | Notebook | Contenu |
|---|---|---|
| 1 | `eurosat.ipynb` | Exploration : répartition des classes, noms de fichiers, tailles, fichiers corrompus, doublons, statistiques par canal |
| 2 | `preprocessing.ipynb` | Split stratifié 70/15/15, normalisation (stats du train), augmentation (flips + rotations à 90°), DataLoaders |
| 3 | `benchmark.ipynb` | Benchmark d'architectures : MLP, CNN, CNN régularisé, augmentation, ResNet18 from scratch, pondération des classes |
| 4 | `transfer.ipynb` | Transfer learning ResNet18 pré-entraîné ImageNet : backbone gelé vs fine-tuning, résolution 64 / 128 / 224 |

`benchmark.ipynb` et `transfer.ipynb` réutilisent le préprocessing via `%run preprocessing.ipynb`.

## Fichiers générés

- `splits.json` : indices train / val / test (seed 42), pour que tous les modèles voient les mêmes images
- `train_stats.json`, `eurosat_stats.json` : moyennes et écarts-types par canal
- `runs/` : logs TensorBoard de chaque étape

## Lancer

```bash
pip install torch torchvision scikit-learn matplotlib tensorboard nbformat
tensorboard --logdir runs
```

Le dataset est téléchargé automatiquement dans `data/` au premier lancement. Les poids des modèles (`checkpoints/`) ne sont pas versionnés.
