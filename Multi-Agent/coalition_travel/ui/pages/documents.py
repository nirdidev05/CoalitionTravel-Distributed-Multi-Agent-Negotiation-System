"""Page « Documents (RAG) » : consulter, ajouter, chercher, interroger les documents, avec les sources."""

import streamlit as st

from coalition_travel.ui.components import call, table


def render(client) -> None:
    st.title("Documents (RAG)")
    st.caption(
        "Assistant de lecture de documents. **Isolé du moteur de calcul** : aucun prix, aucune négociation "
        "ni coalition ne lit ces documents. Les extraits sont des données non fiables."
    )
    status = call(client.rag_status)
    if status is None:
        return
    (st.success if status["status"] == "ok" else st.warning)(status["detail"])
    if status.get("embedding_model"):
        st.caption(
            f"Embeddings : `{status['embedding_model']}` · réponses : `{status['answer_model']}` — "
            f"{status['answer_model_note']}"
        )
    documents = call(client.rag_documents) or []
    tabs = st.tabs(["Corpus", "Ajouter", "Rechercher", "Poser une question"])
    with tabs[0]:
        corpus_tab(client, documents)
    with tabs[1]:
        add_tab(client)
    with tabs[2]:
        search_tab(client)
    with tabs[3]:
        question_tab(client)


def corpus_tab(client, documents: list[dict]) -> None:
    if st.button("Indexer le corpus synthétique du projet", icon="📚"):
        loaded = call(client.rag_corpus, spinner="Calcul des embeddings…")
        if loaded:
            st.success(f"{loaded['documents']} document(s) indexé(s).")
            st.rerun()
    if not documents:
        st.info("Aucun document indexé : ajoutez-en un ou indexez le corpus du projet.")
        return
    table(
        [
            {
                "Document": d["document_id"],
                "Source": d["source"],
                "Passages": d["chunks"],
                "Caractères": d["characters"],
            }
            for d in documents
        ]
    )
    chosen = st.selectbox("Voir les passages d'un document", [d["document_id"] for d in documents])
    for chunk in call(lambda: client.rag_chunks(chosen)) or []:
        with st.expander(f"Passage {chunk['index']} · `{chunk['chunk_id']}`"):
            st.write(chunk["text"])
    deleted = st.button("Supprimer ce document", icon="🗑️") and call(
        lambda: client.rag_delete(chosen)
    )
    if deleted:
        st.rerun()


def add_tab(client) -> None:
    identifier = st.text_input("Identifiant du document", placeholder="ex. regle-bagages")
    body = st.text_area("Texte", height=160)
    if st.button(
        "Indexer ce texte", type="primary", disabled=not (identifier.strip() and body.strip())
    ):
        added = call(lambda: client.rag_add(identifier, body), spinner="Calcul des embeddings…")
        if added:
            st.success(
                f"Document « {added['document_id']} » indexé en {added['chunks']} passage(s)."
            )
    uploaded = st.file_uploader("…ou un fichier .txt / .md (200 Ko max)", type=["txt", "md"])
    if uploaded is not None and st.button("Indexer le fichier"):
        added = call(
            lambda: client.rag_upload(uploaded.name, uploaded.getvalue()), spinner="Embeddings…"
        )
        if added:
            st.success(f"Fichier indexé en {added['chunks']} passage(s).")


def search_tab(client) -> None:
    query = st.text_input("Recherche", placeholder="ex. seuil d'éligibilité d'un groupe")
    columns = st.columns(2)
    top_k = columns[0].slider("Nombre de passages", 1, 10, 4)
    threshold = columns[1].slider("Score minimal (similarité cosinus)", -1.0, 1.0, 0.0, 0.05)
    if st.button("Chercher", type="primary", disabled=not query.strip()):
        hits = call(lambda: client.rag_search(query, top_k, threshold), spinner="Recherche…")
        if hits is not None and not hits:
            st.info("Aucun passage au-dessus du score minimal.")
        for hit in hits or []:
            st.markdown(
                f"**{hit['rank']}. `{hit['document_id']}`** — similarité **{hit['score']:.3f}**"
            )
            st.progress(max(0.0, min(1.0, hit["score"])))
            st.write(hit["text"])
            st.caption(f"source : {hit['source']} · passage {hit['chunk_id']}")


def question_tab(client) -> None:
    question = st.text_input(
        "Question sur les documents", placeholder="ex. À partir de combien de voyageurs ?"
    )
    top_k = st.slider("Passages fournis au modèle", 1, 8, 4, key="answer_k")
    if st.button("Répondre à partir des documents", type="primary", disabled=not question.strip()):
        result = call(
            lambda: client.rag_answer(question, top_k, None), spinner="Le modèle rédige la réponse…"
        )
        if result is None:
            return
        (st.success if result["grounded"] else st.warning)(result["answer"])
        served = result["model"]["served"] or "—"
        st.caption(
            f"Modèle de réponse : demandé `{result['model']['requested']}`, a répondu `{served}`. "
            f"{result.get('note', '')}"
        )
        for source in result["sources"]:
            mark = "✅ cité" if source.get("cited") else "non cité"
            with st.expander(
                f"[{source['rank']}] {source['document_id']} — score {source['score']:.3f} — {mark}"
            ):
                st.write(source["text"])
                st.caption(source["source"])
