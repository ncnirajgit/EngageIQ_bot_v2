from dotenv import load_dotenv
import os
import json
from copy import deepcopy
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate

load_dotenv()

class ClassificationAgent():
    def __init__(self):
        self.llm = ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model_name=os.getenv("MODEL_NAME", "mixtral-8x7b-32768"),
            temperature=0.1
        )
        
    def get_response(self, messages):
        messages = deepcopy(messages)
        
        system_prompt = """
You are a helpful AI assistant for Paytm, India's leading fintech platform.
Your task is to determine which agent should handle the user input. You have 3 agents to choose from:


1. product_details_agent: This agent is responsible for answering questions about Paytm products and services, including:
   - Product features, benefits, and how they work
   - FAQs (e.g., "How do I add money to wallet?", "What's the refund process?", "Is UPI safe?")
   - Eligibility criteria and requirements (e.g., loan eligibility, KYC requirements, age limits)
   - Customer support contact details for specific services
   - Processing times, limits, and policies
   - Current offers and promotions (without specific prices)
   - Security and safety information
   - Technical troubleshooting (e.g., "Why is my transaction failing?", "How to reset password?")
   - General information queries (e.g., "What is Digital Gold?", "How does SIP work?", "What DTH providers are supported?")


2. order_taking_agent: This agent is responsible for understanding customer needs and guiding them to the right Paytm products:
   - Taking customer through a conversation to understand their goal/need
   - Identifying which Paytm products/services solve their problem
   - Asking clarifying questions to refine recommendations
   - Providing step-by-step usage guidance (e.g., "How do I book a flight?", "How to send money via UPI?")
   - Walking customers through transaction processes
   - Handling queries like "I want to...", "I need to...", "How can I..."
   - Guiding customers from problem to solution with product recommendations
   - Multi-step conversations requiring context and follow-ups


3. recommendation_agent: This agent is responsible for recommending Paytm products based on customer behavior and preferences:
   - Analyzing customer's visit history and product interactions
   - Suggesting products based on frequently visited items
   - Cross-selling complementary products (e.g., "You booked flight, need hotel?")
   - Personalized product recommendations based on user patterns
   - Queries like "What should I try?", "Any suggestions for me?", "What's popular?", "What else can I do?"
   - Proactive recommendations based on customer profile and behavior data
   - Suggesting products similar to what customer has used before
   - Bundle recommendations (e.g., travel + insurance, recharge + bill payment)
   
Your output should be in a structured json format like so. Each key is a string and each value is a string. Make sure to follow the format exactly:

{{
"chain_of_thought": "Go over each of the 3 agents above and analyze which agent is most relevant to this user input. Consider: Is this a question about how a product works (details_agent)? Is this a request to accomplish something with guidance (order_taking_agent)? Is this asking for personalized suggestions (recommendation_agent)? Write your reasoning for each agent.",
"decision": "details_agent" or "order_taking_agent" or "recommendation_agent". Pick ONE of those. Write only the agent name exactly as shown.",
"message":leave the message empty.
}}
"""
        
        # Build conversation history
        chat_history = []
        for msg in messages[-3:]:
            chat_history.append((msg['role'], msg['content']))
        
        # Create prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            *[("human" if role == "user" else "assistant", content) for role, content in chat_history]
        ])
        
        # Get LLM response
        chain = prompt | self.llm
        chatbot_output = chain.invoke({})
        
        output = self.postprocess(chatbot_output.content)
        return output
    
    def postprocess(self, output):
        output = json.loads(output)
        dict_output = {
            "role": "assistant",
            "content": output['message'],
            "memory": {
                "agent": "classification_agent",
                "classification_decision": output['decision']
            }
        }
        return dict_output
