from autogen import UserProxyAgent
from agents.classifier_agent import get_classifier_agent


sample_tickets = [

    "My mouse is not functional."
]

def get_user_agent():

    user = UserProxyAgent(

        name = "User",
        human_input_mode="NEVER",
        code_execution_config=False,
    )

    return user


def run_test():
    user = get_user_agent()
    classifier = get_classifier_agent()

    for ticket in sample_tickets:
        print(f"\n Ticket: {ticket}")
        user.initiate_chat(

            recipient=classifier,
            message=f"Classify this ticket: {ticket}",
            max_turns=1
        )



if __name__ == "__main__":
    run_test()