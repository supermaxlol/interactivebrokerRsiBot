from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv('ALPACA_API_KEY')
secret_key = os.getenv('ALPACA_SECRET_KEY')

print(f"API Key: {api_key}")
print(f"Secret Key: {secret_key[:8]}...{secret_key[-4:] if secret_key else 'None'}")

# Test with minimal connection
try:
    from alpaca.trading.client import TradingClient
    
    # Try both paper and live to see which works
    print("\n🧪 Testing Paper Trading connection...")
    paper_client = TradingClient(api_key, secret_key, paper=True)
    account = paper_client.get_account()
    print(f"✅ Paper Trading works! Account: {account.account_number}")
    
except Exception as e:
    print(f"❌ Paper Trading failed: {e}")
    
    try:
        print("\n🧪 Testing Live Trading connection...")
        live_client = TradingClient(api_key, secret_key, paper=False)
        account = live_client.get_account()
        print(f"✅ Live Trading works! Account: {account.account_number}")
    except Exception as e2:
        print(f"❌ Live Trading also failed: {e2}")