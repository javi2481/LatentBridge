# E07 con embeddings reales

El experimento de alineación (E07) se ejecutó con un generador sintético. Para responder la pregunta con modelos reales hace falta generar embeddings del **mismo texto** con dos modelos distintos y pasarlos emparejados (fila *i* de A y fila *i* de B corresponden al mismo texto).

## Pasos (en tu máquina, CPU alcanza)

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
