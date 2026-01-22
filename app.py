import os 
import google.generativeai as genai 
from pdfextractor import text_extractor
import streamlit as st
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter  # For chunking
from langchain_community.vectorstores import FAISS

# Lets configure the models 
gemini_key=os.getenv('Google-API-Key1')
genai.configure(api_key=gemini_key)
model=genai.GenerativeModel('gemini-2.5-flash-lite')

# Congigure Embedding Model
embedding_model=HuggingFaceBgeEmbeddings(model_name='all-MiniLM-L6-v2')

# Lets create the main page
st.title(':violet[ChatBot:] :blue(AI Assisted Chatbot using RAG)')
tips='''
Follow the steps to use the application:-
* Upload your PDF Documents in sidebar.
* Write a query and start the chat.
'''
st.text(tips)

# Lets create the sidebar
st.sidebar.title(':green[Upload your file here]')
st.sidebar.subheader('Upload PDF file only')
pdf_file=st.sidebar.file_uploader('Upload here',type=['pdf'])
if pdf_file:
    st.sidebar.success('File uploaded successfuly')

    file_text=text_extractor(pdf_file)

    # Step1: Chunking 
    splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    chunks=splitter.split_text(file_text)

    # Step3: Create the vector database (FAISS)
    vector_store=FAISS.from_texts(chunks,embedding_model)
    retriever=vector_store.as_retriever(search_kwargs={'k':3})

    def generate_content(query):

        # Step3:Retrival (R)
        retriever_docs=retriever.invoke(query)
        context='\n'.join([d.page_content for d in retriever_docs])

        # Step7:Augmenting (A)
        augmneted_prompt=f'''
        <Role> You are a helpful assistant using RAG.
        <Goal> Answer the question asked by the user.Here is the question:{query}
        <Context> Here are the documents retrieved from the vector database to support the answer which you have to generate{context}'''

        # STEP8: Generation (G)
        response=model.generate_content(augmneted_prompt)
        return response.text
    
    # Create Chatbot in order to start the conversation 
    # To intialise a chat create history if not created 
    if 'history' not in st.session_state:
        st.session_state.history=[]

    # We need to display the history
    for msg in st.session_state.history:
        if msg['role']=='user':
            st.info(f'USER:  {msg['text']}')
        else:
            st.warning(f'CHATBOT: {msg['text']}')

    # Input from the userbusing streamlit form
    with st.form('Chatbot Form',clear_on_submit=True):
        user_query=st.text_area('Ask Anything: ')
        send=st.form_submit_button('Send')


    # Start the conversation and append outputs and query in history
    if user_query and send:
        st.session_state.history.append({'role':'user','text':user_query})
        st.session_state.history.append({'role':'chatbot','text':generate_content(user_query)})
        st.rerun()
