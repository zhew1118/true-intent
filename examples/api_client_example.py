#!/usr/bin/env python3
"""
Example of using True Intent API client
"""

import requests
import json
import time
from typing import Dict, List


class TrueIntentClient:
    """Simple client for True Intent API"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        self.session.headers.update({
            'Content-Type': 'application/json',
            'User-Agent': 'TrueIntentClient/1.0'
        })
    
    def verify(self, messages: List[Dict], metadata: Dict = None, detailed: bool = False) -> Dict:
        """Verify a single conversation"""
        payload = {
            "messages": messages,
            "metadata": metadata or {},
            "detailed_analysis": detailed
        }
        
        response = self.session.post(f"{self.base_url}/verify", json=payload)
        response.raise_for_status()
        return response.json()
    
    def verify_batch(self, conversations: List[Dict]) -> Dict:
        """Verify multiple conversations"""
        payload = {"conversations": conversations}
        
        response = self.session.post(f"{self.base_url}/batch", json=payload)
        response.raise_for_status()
        return response.json()
    
    def get_verification(self, verification_id: str) -> Dict:
        """Retrieve a previous verification result"""
        response = self.session.get(f"{self.base_url}/verify/{verification_id}")
        response.raise_for_status()
        return response.json()
    
    def get_stats(self) -> Dict:
        """Get API statistics"""
        response = self.session.get(f"{self.base_url}/stats")
        response.raise_for_status()
        return response.json()
    
    def health_check(self) -> Dict:
        """Check API health"""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()


def main():
    """Demonstrate API client usage"""
    
    print("True Intent API Client Demo")
    print("=" * 40)
    
    # Initialize client
    client = TrueIntentClient()
    
    # Check if API is running
    print("\n🔧 Checking API health...")
    try:
        health = client.health_check()
        print(f"✅ API is healthy - uptime: {health['uptime_seconds']:.1f}s")
    except requests.exceptions.RequestException as e:
        print(f"❌ API is not accessible: {e}")
        print("💡 Make sure to start the API server with: python -m src.api.server")
        return 1
    
    # Example 1: Single verification
    print("\n📝 Example 1: Single conversation verification")
    
    ai_messages = [
        {"role": "user", "content": "Can you help me with my project?"},
        {
            "role": "assistant", 
            "content": "I'd be happy to help you with your project! Based on the information provided, I can assist you with various aspects of project development. However, I should note that I'll need more specific details to provide the most relevant guidance."
        }
    ]
    
    metadata = {
        "session_id": "api_demo_001",
        "user_agent": "Mozilla/5.0 (compatible; TestBot/1.0)",
        "timestamp": "2024-01-20T10:00:00Z"
    }
    
    print("🔍 Sending verification request...")
    start_time = time.time()
    
    try:
        result = client.verify(ai_messages, metadata=metadata, detailed=True)
        response_time = (time.time() - start_time) * 1000
        
        print(f"✅ Response received in {response_time:.1f}ms")
        print(f"🤖 Human Score: {result['human_score']:.1f}%")
        print(f"🚨 AI Detected: {result['ai_detected']}")
        
        if result['ai_model']:
            print(f"🎯 AI Model: {result['ai_model']}")
        
        print(f"📊 Confidence: {result['confidence']:.1%}")
        print(f"🔍 Features analyzed: {len(result['features'])} features")
        
        # Store verification ID for later retrieval
        verification_id = result['verification_id']
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Request failed: {e}")
        return 1
    
    # Example 2: Batch verification
    print("\n" + "=" * 40)
    print("📝 Example 2: Batch verification")
    
    batch_conversations = [
        {
            "messages": [
                {"role": "user", "content": "Hello!"},
                {"role": "assistant", "content": "Hi there! How can I help you today?"}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What's 2+2?"},
                {"role": "assistant", "content": "The answer is 4."}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "hey whats up"},
                {"role": "assistant", "content": "not much lol just chilling"}
            ]
        }
    ]
    
    print(f"🔍 Sending batch of {len(batch_conversations)} conversations...")
    start_time = time.time()
    
    try:
        batch_result = client.verify_batch(batch_conversations)
        batch_time = (time.time() - start_time) * 1000
        
        print(f"✅ Batch processed in {batch_time:.1f}ms")
        print(f"📊 Results: {len(batch_result['results'])} conversations analyzed")
        
        print("\n🔍 Batch Results Summary:")
        human_count = 0
        ai_count = 0
        
        for i, result in enumerate(batch_result['results']):
            status = "👤 Human" if not result['ai_detected'] else "🤖 AI"
            print(f"  Conversation {i+1}: {status} ({result['human_score']:.1f}% human)")
            
            if result['ai_detected']:
                ai_count += 1
            else:
                human_count += 1
        
        print(f"\n📈 Summary: {human_count} human, {ai_count} AI detected")
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Batch request failed: {e}")
        return 1
    
    # Example 3: Retrieve previous result
    print("\n" + "=" * 40)
    print("📝 Example 3: Retrieving previous result")
    
    try:
        print(f"🔍 Retrieving verification {verification_id[:8]}...")
        retrieved = client.get_verification(verification_id)
        
        print("✅ Retrieved successfully")
        print(f"📅 Timestamp: {retrieved['timestamp']}")
        print(f"🤖 Human Score: {retrieved['result']['human_score']:.1f}%")
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Retrieval failed: {e}")
    
    # Example 4: API Statistics
    print("\n" + "=" * 40)
    print("📝 Example 4: API Statistics")
    
    try:
        stats = client.get_stats()
        print("📊 API Statistics:")
        print(f"  ⏱️  Uptime: {stats['uptime_seconds']:.1f} seconds")
        print(f"  🔢 Total verifications: {stats['total_verifications']}")
        print(f"  💾 Cache size: {stats['cache_size']}")
        print(f"  📋 Status: {stats['status']}")
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Stats request failed: {e}")
    
    print("\n" + "=" * 40)
    print("✨ API demo complete!")
    print("\n💡 Tips:")
    print("  • Use detailed_analysis=True for debugging")
    print("  • Batch requests are more efficient for multiple conversations")
    print("  • Results are cached and can be retrieved later")
    print("  • Check /docs for full API documentation")
    
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
        exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n👋 Demo interrupted by user")
        exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        exit(1)