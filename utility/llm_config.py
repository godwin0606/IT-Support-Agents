import os
from dotenv import load_dotenv
_ = load_dotenv()


llm_config = {

        "temperature" : 0,
        "model": "sonar-pro",
        "api_key": os.getenv("PERPLEXITY_API_KEY"),
        "base_url": "https://api.perplexity.ai",
        # "api_type":"",
        # "api_version": os.getenv()

}