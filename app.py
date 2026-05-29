import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import LLMMathChain, LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents.agents_types import AgentType
from langchain.agents import Tool, initialize_agent
from dotenv import load_dotenv
from langchain.callbacks import StreamlitCallbackHandler

## Set up the streamlit app
st.set_page_config(page_title="Text to math probem solver and data search assistant",page_icon="!")
st.title("Text to math problem solver using gemma 2")

groq_api_key = st.sidebar.text_input(lable="GROQ API KEY",type="password")

if not groq_api_key:
    st.info("Please add your GROQ API Key to continue")
    st.stop()

llm = ChatGroq(model="")