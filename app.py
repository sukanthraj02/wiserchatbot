import os
import datetime
import time
from dotenv import load_dotenv

# --- NEW: Import Gradio ---
import gradio as gr

# LangChain components (No changes here)
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.messages import AIMessage, HumanMessage
from langchain.schema import Document

# Load environment variables
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")
serper_api_key = os.getenv("SERPER_API_KEY")


# --- Fallback Retriever for API Quota Errors ---
class SimpleTextRetriever:
    """A simple fallback retriever that performs keyword matching."""
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, query: str):
        query_lower = query.lower()
        matched_docs = [doc for doc in self.docs if query_lower in doc.page_content.lower()]
        return matched_docs if matched_docs else self.docs[:1]

    def with_config(self, *args, **kwargs):
        """A mock method to ensure compatibility with LangChain's chains."""
        return self


# --- Fallback Agent for API Key Errors ---
class DummyAgentExecutor:
    """A fallback agent that informs the user about API key issues."""
    async def ainvoke(self, *args, **kwargs):
        return {"output": "I can't connect to the AI service. Please ensure your GOOGLE_API_KEY is valid and has not expired."}


# --- Agent and Tools Setup ---
def get_agent_executor():
    """Initializes and returns the LangChain agent executor."""
    try:
        if not google_api_key:
            raise ValueError("GOOGLE_API_KEY is not set.")
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.7, google_api_key=google_api_key)
        llm.invoke("test") # Test call
    except Exception as e:
        print(f"🔴 FATAL: Could not initialize LLM. Error: {e}")
        return DummyAgentExecutor()
    
    embeddings = None
    try:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=google_api_key)
    except Exception as e:
        print(f"⚠️ Error initializing embeddings: {e}")

    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(script_dir, "knowledge.txt")
        with open(file_path, "r", encoding="utf-8") as f:
            knowledge_base_text = f.read()
    except FileNotFoundError:
        knowledge_base_text = "No knowledge base provided."

    retriever, is_fallback_retriever = None, False
    try:
        if embeddings and knowledge_base_text != "No knowledge base provided.":
            vector_store_path = os.path.join(script_dir, "faiss_index")
            if os.path.exists(vector_store_path):
                vector_store = FAISS.load_local(vector_store_path, embeddings, allow_dangerous_deserialization=True)
            else:
                documents = RecursiveCharacterTextSplitter().create_documents([knowledge_base_text])
                vector_store = FAISS.from_documents(documents, embeddings)
                vector_store.save_local(vector_store_path)
            retriever = vector_store.as_retriever()
            print("✅ FAISS retriever initialized successfully.")
        else:
            raise ValueError("Embeddings unavailable.")
    except Exception as e:
        print(f"⚠️ Could not initialize FAISS vector store: {e}. Falling back to simple text retriever.")
        retriever = SimpleTextRetriever(docs=[Document(page_content=knowledge_base_text)])
        is_fallback_retriever = True

    rag_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an assistant for question-answering tasks... <context>{context}</context>"),
        ("human", "{input}"),
    ])
    question_answer_chain = create_stuff_documents_chain(llm, rag_prompt)
    
    if is_fallback_retriever:
        knowledge_base_func = lambda q: question_answer_chain.invoke({"input": q, "context": retriever.invoke(q)})['answer']
    else:
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)
        knowledge_base_func = lambda q: rag_chain.invoke({"input": q})["answer"]

    knowledge_base_tool = Tool(name="knowledge_base_search", description="Use for questions about 'Wiser', its creator, or purpose.", func=knowledge_base_func)
    search_tool = Tool(name="internet_search", description="Searches the internet for real-time information.", func=GoogleSerperAPIWrapper().run) if serper_api_key else None
    time_tool = Tool(name="get_current_time", description="Returns the current date and time.", func=lambda _: datetime.datetime.now().strftime("%A, %B %d, %Y %I:%M %p"))

    tools = [t for t in [knowledge_base_tool, time_tool, search_tool] if t]
    agent_prompt = hub.pull("hwchase17/react-chat")
    agent = create_react_agent(llm, tools, agent_prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

# --- Gradio UI and Logic ---

agent_executor = get_agent_executor()

custom_css = """
/* Main Background and Layout */
.gradio-container { background: linear-gradient(135deg, #111827 0%, #1a202c 50%, #2d3748 100%) !important; }
.gradio-container > .main, .gradio-container > .main > .wrap { background: transparent !important; box-shadow: none !important; }
.gradio-container .gap { padding: 1rem; }
/* Glass Effect Panels */
#chat_column, #history_column { background: rgba(31, 41, 55, 0.2) !important; -webkit-backdrop-filter: blur(20px) !important; backdrop-filter: blur(20px) !important; border: 1px solid rgba(255, 255, 255, 0.1) !important; box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37) !important; border-radius: 20px !important; padding: 1rem !important;}
/* Chatbot Bubbles */
#chatbot { background: transparent !important; box-shadow: none !important; }
#chatbot .user, #chatbot .bot { border-radius: 20px !important; backdrop-filter: blur(10px) !important; box-shadow: 0 4px 12px 0 rgba(0, 0, 0, 0.2) !important; border: 1px solid rgba(255, 255, 255, 0.1) !important; }
#chatbot .user { background-color: rgba(79, 70, 229, 0.6) !important; }
#chatbot .bot { background-color: rgba(55, 65, 81, 0.6) !important; }
/* Input Area */
#input_row { background: rgba(17, 24, 39, 0.4) !important; border-radius: 20px !important; border: 1px solid rgba(255, 255, 255, 0.15) !important; padding: 0.5rem; }
#input_row textarea { background: transparent !important; box-shadow: none !important; border: none !important; }
/* History Panel Styling */
#history_column .gradio-button { width: 100%; }
#history_column .gr-form { background: transparent !important; border: none !important; box-shadow: none !important; }
#history_list .gr-radio > div { gap: 0.5rem !important; }
#history_list label { padding: 0.75rem; border-radius: 0.5rem; cursor: pointer; transition: background-color 0.2s; border: 1px solid transparent; }
#history_list label:hover { background-color: rgba(255, 255, 255, 0.05); }
#history_list input[type="radio"]:checked + label { background-color: rgba(99, 102, 241, 0.4) !important; border: 1px solid rgba(99, 102, 241, 0.6); }
#history_list input[type="radio"] { display: none; }
/* Title Centering */
#title_markdown { text-align: center; }
/* Typing Indicator */
.typing-indicator { display: flex; align-items: center; justify-content: center; padding: 10px; }
.typing-indicator span { height: 8px; width: 8px; background-color: #9CA3AF; border-radius: 50%; display: inline-block; margin: 0 2px; animation: bounce 1.4s infinite ease-in-out both; }
.typing-indicator span:nth-child(1) { animation-delay: -0.32s; }
.typing-indicator span:nth-child(2) { animation-delay: -0.16s; }
@keyframes bounce { 0%, 80%, 100% { transform: scale(0); } 40% { transform: scale(1.0); } }
/* Execution Time */
.execution-time { font-size: 0.75rem; color: #9CA3AF; text-align: right; margin-top: 8px; opacity: 0.8; }
"""

def get_history_list(conversations):
    return [conv['title'] for conv in conversations.values()] or []

async def on_submit(message, history, conversations, current_conv_id):
    """Combined function to handle message submission and response generation."""
    # Add user message to UI and master state
    history.append({"role": "user", "content": message})
    conversations[current_conv_id]['history'] = history
    
    # Add typing indicator
    typing_html = '<div class="typing-indicator"><span></span><span></span><span></span></div>'
    history.append({"role": "assistant", "content": typing_html})
    yield history, conversations

    start_time = time.perf_counter()

    # Convert to LangChain format (excluding the typing indicator)
    langchain_history = [HumanMessage(content=msg['content']) if msg['role'] == 'user' else AIMessage(content=msg['content']) for msg in history[:-1]]
    
    # Get response from the agent
    response = await agent_executor.ainvoke({"input": message, "chat_history": langchain_history})
    bot_message = response.get('output', "Sorry, I encountered an error.")

    end_time = time.perf_counter()
    duration = end_time - start_time
    
    # Format final response with execution time
    execution_time_html = f'<p class="execution-time">Generated in {duration:.2f} seconds</p>'
    final_content = f"{bot_message}{execution_time_html}"

    # Replace typing indicator with the final response
    history[-1] = {"role": "assistant", "content": final_content}
    
    # Update master state again with the final history
    conversations[current_conv_id]['history'] = history
    
    yield history, conversations

def start_new_chat(conversations):
    """Adds a new conversation to the state."""
    new_id = f"chat_{datetime.datetime.now().timestamp()}"
    conversations[new_id] = {'title': 'New Chat', 'history': []}
    return conversations, new_id, [], get_history_list(conversations), new_id

def switch_chat(conversations, selected_title):
    """Loads a selected conversation from history."""
    conv_id_to_load = next((cid for cid, data in conversations.items() if data['title'] == selected_title), None)
    if conv_id_to_load:
        return conv_id_to_load, conversations[conv_id_to_load]['history']
    return None, []

def update_chat_title(conversations, current_conv_id):
    """Updates a conversation's title based on its first user message."""
    if current_conv_id and conversations[current_conv_id]['title'] == 'New Chat':
        history = conversations[current_conv_id]['history']
        if history and history[0]['role'] == 'user':
            first_message = history[0]['content']
            new_title = first_message[:30] + '...' if len(first_message) > 30 else first_message
            conversations[current_conv_id]['title'] = new_title
    return conversations, get_history_list(conversations)

def clear_history():
    """Resets the entire chat history state."""
    return {}, None, [], [], None

# Build the Gradio Interface
with gr.Blocks(css=custom_css, theme=gr.themes.Default(primary_hue="indigo", secondary_hue="gray")) as demo:
    conversations = gr.State({})
    current_conv_id = gr.State(None)

    with gr.Row():
        with gr.Column(scale=1, elem_id="history_column"):
            new_chat_btn = gr.Button("+ New Chat", variant="primary")
            gr.Markdown("## History")
            history_list = gr.Radio([], label="Conversations", interactive=True, elem_id="history_list")
            clear_btn = gr.Button("Clear History")
        
        with gr.Column(scale=3, elem_id="chat_column"):
            gr.Markdown("# Wiser 🧠\n*Powered by Google Gemini*", elem_id="title_markdown")
            chatbot = gr.Chatbot(height=600, elem_id="chatbot", type="messages", avatar_images=(None, "https://www.gstatic.com/lamda/images/gemini_sparkle_v002_d47353b.svg"), show_copy_button=True, render_markdown=True)
            with gr.Row(elem_id="input_row"):
                txt = gr.Textbox(show_label=False, placeholder="Ask me anything...", container=False, scale=7)
                submit_btn = gr.Button("Send", variant="primary", scale=1)

    # Event handlers
    new_chat_btn.click(start_new_chat, [conversations], [conversations, current_conv_id, chatbot, history_list, history_list])
    history_list.select(switch_chat, [conversations, history_list], [current_conv_id, chatbot])
    clear_btn.click(clear_history, [], [conversations, current_conv_id, chatbot, history_list, history_list])

    # Main chat submission logic
    txt.submit(on_submit, [txt, chatbot, conversations, current_conv_id], [chatbot, conversations]).then(
        update_chat_title, [conversations, current_conv_id], [conversations, history_list]
    ).then(lambda: "", None, txt)
    
    submit_btn.click(on_submit, [txt, chatbot, conversations, current_conv_id], [chatbot, conversations]).then(
        update_chat_title, [conversations, current_conv_id], [conversations, history_list]
    ).then(lambda: "", None, txt)

    def initial_load():
        """A single function to initialize the app state cleanly."""
        return start_new_chat({})

    demo.load(initial_load, None, [conversations, current_conv_id, chatbot, history_list, history_list])

if __name__ == "__main__":
    demo.launch(debug=True)

