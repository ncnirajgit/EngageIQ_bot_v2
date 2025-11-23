import json
import pandas as pd
import os
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from copy import deepcopy
from dotenv import load_dotenv

load_dotenv()

class RecommendationAgent():
    def __init__(self, apriori_recommendation_path, popular_recommendation_path):
        self.llm = ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model_name=os.getenv("MODEL_NAME", "mixtral-8x7b-32768"),
            temperature=0.3
        )
        
        # Load recommendation data (keeping this logic as is)
        with open(apriori_recommendation_path, 'r') as file:
            self.apriori_recommendations = json.load(file)
        
        self.popular_recommendations = pd.read_csv(popular_recommendation_path)
        self.products = self.popular_recommendations['product_name'].tolist()
        self.product_categories = self.popular_recommendations['product_category'].tolist()
    
    def get_apriori_recommendation(self, products, top_k=5):
        recommendation_list = []
        for product in products:
            if product in self.apriori_recommendations:
                recommendation_list += self.apriori_recommendations[product]
        
        # Sort recommendation list by "confidence"
        recommendation_list = sorted(recommendation_list, key=lambda x: x['confidence'], reverse=True)
        
        recommendations = []
        recommendations_per_category = {}
        
        for recommendation in recommendation_list:
            # If Duplicated recommendations then skip
            if recommendation in recommendations:
                continue
            
            # Limit 2 recommendations per category
            product_category = recommendation['product_category']
            if product_category not in recommendations_per_category:
                recommendations_per_category[product_category] = 0
            
            if recommendations_per_category[product_category] >= 2:
                continue
            
            recommendations_per_category[product_category] += 1
            
            # Add recommendation
            recommendations.append(recommendation['product_name'])
            
            if len(recommendations) >= top_k:
                break
        
        return recommendations
    
    def get_popular_recommendation(self, product_categories=None, top_k=5):
        recommendations_df = self.popular_recommendations
        
        if type(product_categories) == str:
            product_categories = [product_categories]
        
        if product_categories is not None:
            recommendations_df = self.popular_recommendations[
                self.popular_recommendations['product_category'].isin(product_categories)
            ]
        
        recommendations_df = recommendations_df.sort_values(by='number_of_transactions', ascending=False)
        
        if recommendations_df.shape[0] == 0:
            return []
        
        recommendations = recommendations_df['product_name'].tolist()[:top_k]
        return recommendations
    
    def recommendation_classification(self, messages):
        system_prompt = """ You are a helpful AI assistant for Paytm app application which provide different type of services like BANKING & FINANCIAL SERVICES, Investment & Wealth etc.. We have 3 types of recommendations:

1. Apriori Recommendations: These are recommendations based on the user's product category visit history. We recommend products that are frequently visited/availed together or subsequently with the product about customer does queries.

2. Popular Recommendations: These are recommendations based on the popularity of product category in the Paytm app. We recommend products that are popular among customers.

3. Popular Recommendations by Category: Here the user asks to recommend them product in a category. Like what investment options do you recommend me to get?. We recommend items that are popular in the category of the user's requested category.

Here is the list of products in the Paytm app:
""" + ",".join(self.product_name) + """

Here is the list of Categories we have in the Paytm app:
""" + ",".join(self.product_categories) + """

Your task is to determine which type of recommendation to provide based on the user's message.

Your output should be in a structured json format like so. Each key is a string and each value is a string. Make sure to follow the format exactly:

{{
"chain of thought": Write down your critical thinking about what type of recommendation is this input relevant to.
"recommendation_type": "apriori" or "popular" or "popular by category". Pick one of those and only write the word.
"parameters": This is a python list. It's either a list of of items for apriori recommendations or a list of categories for popular by category recommendations. Leave it empty for popular recommendations. Make sure to use the exact strings from the list of items and categories above.
}}
"""
        
        # Build conversation history
        chat_history = []
        for msg in messages[-3:]:
            chat_history.append((msg['role'], msg['content']))
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            *[("human" if role == "user" else "assistant", content) for role, content in chat_history]
        ])
        
        chain = prompt | self.llm
        chatbot_output = chain.invoke({})
        
        output = self.postprocess_classification(chatbot_output.content)
        return output
    
    def get_response(self, messages):
        messages = deepcopy(messages)
        
        recommendation_classification = self.recommendation_classification(messages)
        recommendation_type = recommendation_classification['recommendation_type']
        recommendations = []
        
        if recommendation_type == "apriori":
            recommendations = self.get_apriori_recommendation(recommendation_classification['parameters'])
        elif recommendation_type == "popular":
            recommendations = self.get_popular_recommendation()
        elif recommendation_type == "popular by category":
            recommendations = self.get_popular_recommendation(recommendation_classification['parameters'])
        
        if recommendations == []:
            return {"role": "assistant", "content": "Sorry, I can't help with that. Can I help you with other Paytm related query?"}
        
        # Respond to User
        recommendations_str = ", ".join(recommendations)
        
        system_prompt = f"""
You are a helpful AI assistant for Paytm app application which provide different type of services like BANKING & FINANCIAL SERVICES, Investment & Wealth etc..
your task is to recommend items to the user based on their input message. And respond in a friendly but concise way. And put it an unordered list with a very small description.
I will provide what items you should recommend to the user based on their order in the user message.
"""
        
        prompt_text = f"""
{messages[-1]['content']}

Please recommend me those items exactly: {recommendations_str}
"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", prompt_text)
        ])
        
        chain = prompt | self.llm
        chatbot_output = chain.invoke({})
        
        output = self.postprocess(chatbot_output.content)
        return output
    
    def postprocess_classification(self, output):
        output = json.loads(output)
        dict_output = {
            "recommendation_type": output['recommendation_type'],
            "parameters": output['parameters'],
        }
        return dict_output
    
    def get_recommendations_from_order(self, messages, order):
        products = []
        for product in order:
            products.append(product['item'])
        
        recommendations = self.get_apriori_recommendation(products)
        recommendations_str = ", ".join(recommendations)
        
        system_prompt = f"""
You are a helpful AI assistant for Paytm app application which provide different type of services like BANKING & FINANCIAL SERVICES, Investment & Wealth etc..
your task is to recommend items to the user based on query of other product.
I will provide what items you should recommend to the user based on their product query in the user message.
"""
        
        prompt_text = f"""
{messages[-1]['content']}

Please recommend me those items exactly: {recommendations_str}
"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", prompt_text)
        ])
        
        chain = prompt | self.llm
        chatbot_output = chain.invoke({})
        
        output = self.postprocess(chatbot_output.content)
        return output
    
    def postprocess(self, output):
        output = {
            "role": "assistant",
            "content": output,
            "memory": {"agent": "recommendation_agent"}
        }
        return output
