## indexer.py

### Todo


### Done

- ~~Accept embeddings as parameter in `build_vectorstore`~~ (DI, optional param with backward compat)
- ~~Move `_make_pdf_page`/`_pdf_bytes_with_text` from conftest to `tests/helpers.py`~~ (renamed without underscore prefix)
- ~~Decouple `split_chunks` unit tests from `extract_texts`~~ (synthetic dicts)
- ~~Guard for corrupt/unreadable PDFs in `extract_texts`~~ (catches `PdfReadError`, prints warning, continues)

## query.py

### Todo

- Is there some configuration needed on the OpenAI swarm system?
- Add test for `load_config` when `PROXY_BASE_URL=""` (empty string edge case)

### Done

- ~~Narrow `except Exception` to `except ImportError` in vectorstore loading~~ (added `os.path.exists` guard for missing index)
- ~~Add unit test for `load_config` error path (missing `PROXY_BASE_URL` key)~~
- ~~Replace hand-parsed `env` file with `python-dotenv`~~ (`load_dotenv()` + `os.environ.get()`)
- ~~Add test for FAISS index missing fallback~~ (`test_vectorstore_falls_back_to_empty_when_index_missing`)
- ~~Warn LLM agents when vectorstore is empty~~ (`retrieve()` returns warning string via `isinstance` check)

### Future improvements

- Defer vectorstore loading (lazy/factory) to avoid import-time side effects
- Dependency-inject vectorstore into `retrieve()` for cleaner testing
