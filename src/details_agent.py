from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone
from copy import deepcopy

load_dotenv()

class DetailsAgent():
    def __init__(self):
        self.llm = ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model_name=os.getenv("MODEL_NAME", "mixtral-8x7b-32768"),
            temperature=0.1
        )
        
        # Initialize HuggingFace embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Initialize Pinecone
        self.pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index_name = os.getenv("PINECONE_INDEX_NAME")
        
    def get_closest_results(self, user_message, top_k=2):
        # Use Pinecone vector store for retrieval
        vectorstore = PineconeVectorStore(
            index_name=self.index_name,
            embedding=self.embeddings,
            namespace="ns1"
        )
        
        # Search for similar documents
        results = vectorstore.similarity_search(user_message, k=top_k)
        return results
    
    def get_response(self, messages):
        messages = deepcopy(messages)
        user_message = messages[-1]['content']
        
        # Get relevant context from Pinecone
        results = self.get_closest_results(user_message)
        source_knowledge = "\n".join([doc.page_content.strip() + '\n' for doc in results])
        
        prompt_text = f"""
Using the contexts below, answer the query.

Contexts:
{source_knowledge}

Query: {user_message}
"""
        
        system_prompt = """ You are a customer support agent for Paytm. You should answer every question as if you are expert Customer Support & Query Handler and provide the neccessary information to the user regarding their query """
        
        # Create prompt template
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", prompt_text)
        ])
        
        # Get LLM response
        chain = prompt | self.llm
        chatbot_output = chain.invoke({})
        
        output = self.postprocess(chatbot_output.content)
        return output
    
    def postprocess(self, output):
        output = {
            "role": "assistant",
            "content": output,
            "memory": {"agent": "details_agent"}
        }
        return output
