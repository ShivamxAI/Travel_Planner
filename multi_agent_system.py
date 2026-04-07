import os
from dotenv import load_dotenv
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

load_dotenv()

# Define the Shared State Structure
class TravelState(TypedDict):
    user_request: str
    destinations: str
    itinerary: str
    budget: str
    final_plan: str

# Initializing the LLM with Gemini-2.5-Flash
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    temperature=0.7,
)

# Define the Agent Nodes (Roles) 

def destination_expert(state: TravelState) -> TravelState:
    print("--- [Agent 1] Destination Expert is thinking... ---")
    sys_msg = SystemMessage(content="""You are a world-class travel agent. 
    Based on the user's request, suggest 1 to 3 ideal travel destinations. 
    Briefly explain why each destination fits their request.""")
    hum_msg = HumanMessage(content=state["user_request"])
    
    response = llm.invoke([sys_msg, hum_msg])
    return {"destinations": response.content}

def itinerary_planner(state: TravelState) -> TravelState:
    print("--- [Agent 2] Itinerary Planner is structuring the days... ---")
    sys_msg = SystemMessage(content="""You are an expert itinerary planner. 
    Look at the suggested destinations and the original user request. 
    Create a logical, realistic day-by-day itinerary for the trip.""")
    
    prompt = f"User Request: {state['user_request']}\nSuggested Destinations: {state['destinations']}\n\nPlease provide a structured day-by-day itinerary."
    hum_msg = HumanMessage(content=prompt)
    
    response = llm.invoke([sys_msg, hum_msg])
    return {"itinerary": response.content}

def budget_estimator(state: TravelState) -> TravelState:
    print("--- [Agent 3] Budget Estimator is calculating costs... ---")
    sys_msg = SystemMessage(content="""You are a travel finance expert. 
    Analyze the itinerary and provide a rough cost estimate for the trip.
    Break it down into: Flights/Transport, Accommodation, Food, and Activities.
    Provide a final estimated total range in USD.""")
    
    prompt = f"User Request: {state['user_request']}\nItinerary: {state['itinerary']}\n\nPlease provide a budget breakdown."
    hum_msg = HumanMessage(content=prompt)
    
    response = llm.invoke([sys_msg, hum_msg])
    return {"budget": response.content}

def travel_coordinator(state: TravelState) -> TravelState:
    print("--- [Agent 4] Travel Coordinator is finalizing the plan... ---")
    sys_msg = SystemMessage(content="""You are the lead travel coordinator. 
    Your job is to take the outputs from the Destination Expert, Itinerary Planner, 
    and Budget Estimator, and compile them into one beautiful, easy-to-read final travel plan.
    Use Markdown formatting (headers, bullet points) to make it look professional.""")
    
    prompt = f"Original Request: {state['user_request']}\nDestinations: {state['destinations']}\nItinerary: {state['itinerary']}\nBudget: {state['budget']}\n\nCompile this into the final travel document."
    hum_msg = HumanMessage(content=prompt)
    
    response = llm.invoke([sys_msg, hum_msg])
    return {"final_plan": response.content}

# Build the LangGraph Workflow 

def build_travel_graph() -> StateGraph:
    workflow = StateGraph(TravelState)
    
    workflow.add_node("destination_expert", destination_expert)
    workflow.add_node("itinerary_planner", itinerary_planner)
    workflow.add_node("budget_estimator", budget_estimator)
    workflow.add_node("travel_coordinator", travel_coordinator)
    
    workflow.set_entry_point("destination_expert")
    workflow.add_edge("destination_expert", "itinerary_planner")
    workflow.add_edge("itinerary_planner", "budget_estimator")
    workflow.add_edge("budget_estimator", "travel_coordinator")
    workflow.add_edge("travel_coordinator", END)
    
    return workflow.compile()

# Main Function to Run the Application

def main():
    print("🌍 Welcome to the Multi-Agent Travel Planner! (Powered by Gemini) 🌍")
    print("Type 'exit' or 'quit' to stop the program.\n")
    
    travel_app = build_travel_graph()
    
    while True:
        try:
            user_input = input("\nWhere do you want to go and what is your vibe? (e.g., 'A 5-day relaxing beach trip in Southeast Asia'): ")
            
            if user_input.lower() in ['exit', 'quit']:
                print("Safe travels! Goodbye.")
                break
                
            if not user_input.strip():
                print("Please enter a valid request.")
                continue

            initial_state = {"user_request": user_input}
            
            print("\nStarting the travel planning agents...\n")
            result = travel_app.invoke(initial_state)
            
            print("\n==========================================")
            print("🛫 YOUR FINAL TRAVEL PLAN 🛬")
            print("==========================================\n")
            print(result["final_plan"])
            print("\n==========================================")
            
        except KeyboardInterrupt:
            print("\nProgram interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")
            print("Please ensure your GEMINI_API_KEY is set correctly and you have internet access.")

if __name__ == "__main__":
    # Check for Gemini API Key before running the main function
    if not os.environ.get("GEMINI_API_KEY"):
        print("WARNING: GEMINI_API_KEY environment variable not found.")
        print("Please add it to your .env file.")
    else:
        main()