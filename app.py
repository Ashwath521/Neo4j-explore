import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.graphs import Neo4jGraph
from langchain_openai import ChatOpenAI
from langchain_classic.chains import GraphCypherQAChain

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "")

st.set_page_config(
    page_title="Neo4j Movie Knowledge Graph",
    page_icon="🎬"
)

st.title("🎬 Neo4j Movie Knowledge Graph QA")
st.write("Ask questions about movies, actors, directors, and genres.")

neo4j_uri = os.getenv("NEO4J_URI")
neo4j_username = os.getenv("NEO4J_USERNAME")
neo4j_password = os.getenv("NEO4J_PASSWORD")
neo4j_database = os.getenv("NEO4J_DATABASE")

if not all([neo4j_uri, neo4j_username, neo4j_password, neo4j_database]):
    st.error("Please configure Neo4j credentials in your .env file.")
    st.stop()

if not os.getenv("OPENAI_API_KEY"):
    st.error("Please configure OPENAI_API_KEY in your .env file.")
    st.stop()


@st.cache_resource
def load_graph():
    graph = Neo4jGraph(
        url=neo4j_uri,
        username=neo4j_username,
        password=neo4j_password,
        database=neo4j_database
    )
    graph.refresh_schema()
    return graph


graph = load_graph()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

chain = GraphCypherQAChain.from_llm(
    graph=graph,
    llm=llm,
    verbose=True,
    allow_dangerous_requests=True
)

with st.expander("View Graph Schema"):
    st.text(graph.schema)

sample_questions = [
    "Who was the director of Guardians of the Galaxy?",
    "Which actors acted in Guardians of the Galaxy?",
    "Which movies are in the Action genre?",
    "Who directed Interstellar?",
    "Which movies did Christopher Nolan direct?"
]

question = st.selectbox(
    "Try a sample question or type your own below:",
    sample_questions
)

custom_question = st.text_input("Ask your own question:")

final_question = custom_question if custom_question else question

if st.button("Ask Graph"):
    if final_question.strip():
        with st.spinner("Generating Cypher query and searching Neo4j..."):
            try:
                response = chain.invoke({"query": final_question})
                st.subheader("Answer")
                st.success(response["result"])

                with st.expander("Full Response"):
                    st.write(response)

            except Exception as e:
                st.error("Something went wrong while querying Neo4j.")
                st.exception(e)
    else:
        st.warning("Please enter a question.")