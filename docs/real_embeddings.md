# E07 con embeddings reales

El experimento de alineación (E07) se ejecutó con un generador sintético. Para responder la pregunta con modelos reales hace falta generar embeddings del **mismo texto** con dos modelos distintos y pasarlos emparejados (fila *i* de A y fila *i* de B corresponden al mismo texto).

## Opción A, ya ejecutada: vectores de palabras GloVe (sin Hugging Face)

```bash
mkdir -p downloads
curl -L -o downloads/wiki100.gz https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz
curl -L -o downloads/twitter100.gz https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-twitter-100/glove-twitter-100.gz
python scripts/glove_pairs.py downloads/wiki100.gz downloads/twitter100.gz --rows 20000 --out data/glove
latentbridge-crossmodel --emb-a data/glove/a.npy --emb-b data/glove/b.npy --output results/local_glove.json
```

Descarga ~540 MB; la evaluación tarda menos de un minuto en CPU. Resultado de referencia: `results/crossmodel_glove_wiki_vs_twitter.json`.

## Opción B, ejecutada: modelos de oraciones (en tu máquina, CPU alcanza)

Ejecutada con 5.000 abstracts de SciFact (`scripts/scifact_texts.py`) y dos pares de modelos; resultados en `results/crossmodel_scifact_*.json` y en [results/README.md](../results/README.md).

```bash
python -m pip install -e '.[test]' sentence-transformers
# textos.txt: un texto por línea; por ejemplo, 2000–5000 abstracts de SciFact o frases de un dataset público
python scripts/make_embeddings.py textos.txt \
  --model-a sentence-transformers/all-MiniLM-L6-v2 \
  --model-b BAAI/bge-small-en-v1.5 --out data/
latentbridge-crossmodel --emb-a data/a.npy --emb-b data/b.npy --output results/crossmodel_real.json
```

No subir `data/` al repositorio si los textos no son públicos. `results/crossmodel_real.json` registra modelos, dimensiones y semillas.

## Cómo leer el resultado

- `stiefel` vs `linear`: si el mapa ortonormal queda muy por debajo del lineal libre, la restricción de Stiefel no alcanza para esos dos modelos. Si queda cerca, la restricción es razonable y conserva la geometría del emisor.
- `relative`: alternativa que no requiere aprender un mapa (Moschella et al., 2023).
- `shuffled_control`: tiene que quedar cerca del azar (`chance_recall_at_1`). Si no, hay una fuga de información en el protocolo.
- Usar modelos con distinto tamaño de vector (por ejemplo 384 y 768) también funciona: el mapa de Stiefel es semi-ortogonal.

Esto no prueba comunicación latente entre LLMs: es el paso previo, con embeddings de oraciones. El paso siguiente (estados ocultos de LLMs pequeños con controles causales) está en la hoja de ruta.
