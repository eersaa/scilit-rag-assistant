## indexer.py

### Todo

- Accept embeddings as parameter in `build_vectorstore` (dependency injection for testability + loose coupling)
- Move `_make_pdf_page`/`_pdf_bytes_with_text` from conftest to `tests/helpers.py` (fragile direct conftest imports)
- Decouple `split_chunks` unit tests from `extract_texts` — use synthetic dicts instead
- Guard for corrupt/unreadable PDFs in `extract_texts` (one bad file kills whole pipeline)
- Replace `print` with `logging` in `extract_texts`

## query.py

### Todo

- Is there some configuration needed on the OpenAI swarm system?
- Add test for missing `env` file (`FileNotFoundError` from `load_config`)
- Add test for `os.path.exists` false branch (FAISS index missing, imports succeed → `_EmptyVectorstore`)

### Done

- ~~Narrow `except Exception` to `except ImportError` in vectorstore loading~~ (added `os.path.exists` guard for missing index)
- ~~Add unit test for `load_config` error path (missing `PROXY_BASE_URL` key)~~

### Future improvements

- Defer vectorstore loading (lazy/factory) to avoid import-time side effects
- Dependency-inject vectorstore into `retrieve()` for cleaner testing
