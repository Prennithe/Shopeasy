# ShopEasy RAG Customer Support Chatbot

A small, local-first retrieval-augmented chatbot that answers from ShopEasy policy
documents. It returns the exact policy passages it retrieves rather than asking
a general-purpose model to invent or infer an answer. If no policy passage
matches, it responds exactly: **Information not found.**

## Run locally

1. Use Python 3.10 or newer.
2. Install dependencies:

   ```sh
   python -m pip install -r requirements.txt
   ```

3. Add ShopEasy's approved policy documents as `.txt` or `.md` files under
   `policies/`. Subfolders are supported. The included
   `policies/demo_sample_policies.md` contains fictional test terms only; replace
   or remove it and add approved company policies before answering real
   customer queries.
4. Start the chat interface:

   ```sh
   streamlit run app.py
   ```

## How it works

- Policy files are split into overlapping passages and indexed at startup.
- BM25 ranks passages against each question, with a small set of common
  commerce-policy synonyms to help with wording differences.
- The answer consists only of retrieved policy text. The UI shows the source
  filenames for each answer.
- If the policy directory is empty or the question has no matching policy
  terms, the chatbot returns `Information not found.`

The current retriever is lexical, not a vector embedding model. For better
paraphrase recall, an embeddings model can be added later while retaining the
same strict evidence-only fallback behavior.

## Tests

Run the focused unit tests with:

```sh
python -m unittest discover -s tests -v
```
