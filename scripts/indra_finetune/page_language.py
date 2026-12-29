"""Page language labels of readings, by the dataset's own identifier (ocr/language.py of feat/language-label).
  page_language.py READING.json OUT.json     READING = pages as combine_page.py writes them; OUT = list of labels (id, en, nl ... or undetermined), one per page
LANGUAGE_DIR holds language.py with its data/language-id/ beside it. Run under: uv run --no-project --with staticvectors --with numpy python page_language.py ..."""
import json, os, sys
sys.path.insert(0, os.environ['LANGUAGE_DIR'])
import language

def labels(pages):
    identifier = language.packaged()
    return [identifier.page('\n'.join(line['text'] for line in p['lines'])) for p in pages]

if __name__ == '__main__':
    json.dump(labels(json.load(open(sys.argv[1]))), open(sys.argv[2], 'w'))
