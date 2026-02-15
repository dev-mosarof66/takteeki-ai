"""
Simple test script for testing the backend APIs.

Prerequisites:
1. Install requests: pip install requests
2. Start the server: uvicorn app.main:app --reload
3. Run this script: python test_api.py

Make sure you have set up your .env file with GEMINI_API_KEY!
"""
import requests
import json
from typing import Dict, Any

# API base URL
BASE_URL = "http://localhost:8000"
API_BASE = f"{BASE_URL}/api/ai-agent"


def print_response(title: str, response: requests.Response):
    """Print formatted response."""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)
    print(f"Status Code: {response.status_code}")
    
    try:
        data = response.json()
        print("\nResponse:")
        print(json.dumps(data, indent=2, ensure_ascii=False))
    except:
        print(f"\nResponse Text: {response.text}")
    print("="*60)


def test_health_check():
    """Test health check endpoint."""
    print("\n🔍 Testing Health Check...")
    response = requests.get(f"{API_BASE}/health")
    print_response("Health Check", response)
    return response.status_code == 200


def test_query(message: str, endpoint: str = "/query"):
    """Test a query endpoint."""
    print(f"\n💬 Testing {endpoint} with message: '{message}'...")
    
    payload = {
        "message": message
    }
    
    try:
        response = requests.post(
            f"{API_BASE}{endpoint}",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=60  # 60 seconds timeout for AI responses
        )
        print_response(f"Query: {message}", response)
        return response.status_code == 200
    except requests.exceptions.Timeout:
        print("❌ Request timed out (this can happen with long queries)")
        return False
    except requests.exceptions.ConnectionError:
        print("❌ Connection error - Make sure the server is running!")
        return False
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("  CoachHub AI Agent - API Test Script")
    print("="*60)
    print("\nMake sure the server is running:")
    print("  uvicorn app.main:app --reload")
    print("\nPress Enter to continue or Ctrl+C to cancel...")
    
    try:
        input()
    except KeyboardInterrupt:
        print("\nCancelled.")
        return
    
    # Test 1: Health Check
    if not test_health_check():
        print("\n❌ Health check failed! Is the server running?")
        return
    
    # Test 2: Main Query Endpoint
    print("\n\n" + "="*60)
    print("  Testing Main Query Endpoint")
    print("="*60)
    test_query("Explain the offside rule in football in 1 short entence", "/query")
    
    # # Test 3: Football Query
    # print("\n\n" + "="*60)
    # print("  Testing Football Query Endpoint")
    # print("="*60)
    # test_query("Explain the offside rule in football", "/football-query")
    
    # # Test 4: Training Advice
    # print("\n\n" + "="*60)
    # print("  Testing Training Advice Endpoint")
    # print("="*60)
    # test_query("What are good speed training exercises for football players?", "/training-advice")
    
    # # Test 5: Tactical Analysis
    # print("\n\n" + "="*60)
    # print("  Testing Tactical Analysis Endpoint")
    # print("="*60)
    # test_query("What is pressing in football tactics?", "/tactical-analysis")
    
    # # Test 6: Another Query
    # print("\n\n" + "="*60)
    # print("  Testing Another Query")
    # print("="*60)
    # test_query("What is the best formation for possession-based football?", "/query")
    
    print("\n\n" + "="*60)
    print("  Testing Complete!")
    print("="*60)
    print("\n✅ All tests completed!")
    print("\nYou can also test the APIs at:")
    print(f"  - Interactive Docs: {BASE_URL}/docs")
    print(f"  - Alternative Docs: {BASE_URL}/redoc")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user.")
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()

