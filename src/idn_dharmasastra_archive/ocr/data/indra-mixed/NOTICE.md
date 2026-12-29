# Indra tiny recognizer for laws before 1973

`rec.onnx` (SHA-256 `88a80b802149af0b429c5b855723e0b8e1c78b548d6ad12e7d94c141992d54d6`) is a modified copy of the recognizer `rec.onnx` of [datalab-to/indra-tiny](https://huggingface.co/datalab-to/indra-tiny) (the model set of `indra-ocr` 1.3.1 `tiny`, SHA-256 `b8606c991c411b4f7c95dbe0b87d4de952bcb1fe418190ddfbc53a5080d17019`). Indra and its model weights are licensed under [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

Changes made by this project:

1. The stock recognizer was trained further (CTC loss, quantization-aware, a KL term that keeps clean lines and English lines near the stock output) on 4,046 scan lines of Indonesian laws and 15,000 synthetic law lines. Real labels are text that two of three readers gave exactly.
2. The weights of the stock recognizer and of that trained recognizer were mixed (0.4 stock + 0.6 trained, in floating point) and rounded again onto the stock int8 grid.

The graph and the vocabulary are those of the stock recognizer. The file replaces `rec.onnx` in an Indra `tiny` model folder; `det`, `order`, `orient` and the table models stay stock. It is used only for pages of laws before 1973 (`judge/mixed.py`) and its words are never taken without the rules there.
