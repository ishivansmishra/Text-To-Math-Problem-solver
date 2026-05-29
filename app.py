import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import LLMMathChain, LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents import AgentType
from langchain.agents import Tool, initialize_agent
from dotenv import load_dotenv
from langchain.callbacks import StreamlitCallbackHandler

## Set up the streamlit app
st.set_page_config(page_title="Text to math probem solver and data search assistant",page_icon="!")
st.title("Text to math problem solver using gemma 2")

groq_api_key = st.sidebar.text_input(label="GROQ API KEY",type="password")

if not groq_api_key:
    st.info("Please add your GROQ API Key to continue")
    st.stop()

llm = ChatGroq(model="llama-3.3-70b-versatile",groq_api_key=groq_api_key)


## Initialise the tools 
wikipedia_wrapper = WikipediaAPIWrapper
wikipedia_tool = Tool(
    name="Wikipedia",
    func = wikipedia_wrapper.run,
    description="A tool for searching the internet to find the various information on the tool"
)

## Initialise the tool

math_chain = LLMMathChain.from_llm(llm=llm)

calculator = Tool(
    name = "Calculator",
    func = math_chain.run,
    description = "A tool for answering math related questions. Only input mathematical expression needs to be provided"
)


prompt = """
You are agent task for solving users mathematical question. Logically arrive at the solutions and display it point wise for the question below
Question:{question}
"""

prompt_template = PromptTemplate(
    input_variables=['question'],
    template = prompt
)


## Combine all the tools into chain
chain = LLMChain(llm=llm,prompt=prompt_template)

reasoning_tool = Tool(
    name="Reasoning Tool",
    func = chain.run,
    description = "A tool for answering logic based and reasoning questions."
)

## Initilise the agents
assistant_agent = initialize_agent(
    tools = [wikipedia_tool,calculator,reasoning_tool],
    llm = llm,
    agent = AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)

if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assistant","content":"Hi, I'm a  math chatbot who can answer all your maths problem"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])



## Lets start the interaction
question = st.text_area("Enter you question: ",""
" ")

if st.button("Find my answer"):
    if question:
        with st.spinner("Generate Response.."):
            st.session_state.messages.append({"role":"user","content":question})
            st.chat_message("user").write(question)

            st_cb = StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
            response = assistant_agent.run(st.session_state.messages,callbacks=[st_cb])

            st.session_state.messages.append({"role":"assistant","content":response})
            st.write("## Response: ")
            st.success(response)

    else:
        st.warning("Please enter the question")
