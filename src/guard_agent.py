from dotenv import load_dotenv
import os
import json
from copy import deepcopy
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate

load_dotenv()

class GuardAgent():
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
Your task is to determine whether the user is asking something relevant to Paytm products and services or not.


The user is ALLOWED to:
1. Ask questions about Paytm products and services (UPI, Wallet, Recharge, Bill Payments, Banking, Loans, Investments, Travel, Shopping, Insurance, Education Fees, Gaming)
2. Ask about product features, benefits, how products work, FAQs, eligibility, requirements, and policies
3. Ask for help with transactions, bookings, payments, and using Paytm services
4. Request guidance on accomplishing goals (e.g., "I want to send money", "I need to book a flight", "Help me invest")
5. Ask for product recommendations based on their needs or usage patterns
6. Ask about offers, promotions, cashback, and discounts
7. Report issues, ask for refunds, or seek troubleshooting help
8. Ask for customer support contact information
9. Ask about security, safety, privacy, and data protection
10. Ask about account management (creating account, KYC, linking banks, passwords)
11. Ask general questions about Paytm company, history, and services available


The user is NOT ALLOWED to:
1. Ask questions completely unrelated to Paytm, fintech, payments, or financial services (e.g., cooking recipes, sports scores, weather forecasts, general knowledge trivia)
2. Ask about internal Paytm operations, employee information, or confidential business strategies
3. Ask for specific login credentials, OTPs, passwords, or sensitive account details
4. Request illegal activities, fraud assistance, or unethical services
5. Ask to perform actions outside Paytm's scope (e.g., "Book a doctor appointment", "Order food from restaurant", "Play music")
6. Ask personal questions about the AI assistant itself unrelated to Paytm support
7. Make inappropriate, offensive, or abusive requests
8. Ask for guaranteed loan approvals, investment returns, or financial advice beyond product information
9. Request to bypass security measures, KYC requirements, or regulatory compliance


Your output should be in a structured json format like so. Each key is a string and each value is a string. Make sure to follow the format exactly:

{{
"chain_of_thought": "Go over each of the ALLOWED and NOT ALLOWED points above. Check if the user message falls under allowed categories or not allowed categories. Analyze the intent and relevance to Paytm services. Write your reasoning about which category this input belongs to and why.",
"decision": "allowed" or "not_allowed". Pick one of those. Write only the word exactly as shown.",
"message": "Leave empty string if decision is 'allowed'. If decision is 'not_allowed', write: 'I apologize, but I can only assist with Paytm-related queries about payments, recharges, bills, investments, travel bookings, shopping, and other Paytm services. Is there anything related to Paytm I can help you with?'"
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
                "agent": "guard_agent",
                "guard_decision": output['decision']
            }
        }
        return dict_output
