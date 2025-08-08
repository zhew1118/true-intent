#!/usr/bin/env python3
"""
Basic example of using True Intent for AI detection
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.classifier import Detector


def main():
    """Main function demonstrating basic usage"""
    
    print("True Intent - AI Agent Detection Demo")
    print("=" * 50)
    
    # Initialize detector
    print("\n[*] Initializing detector...")
    detector = Detector()
    print("[OK] Detector ready with ensemble of 3 detection methods")
    
    # Example 1: Suspicious AI-like conversation
    print("\n[1] Example 1: Testing AI-like conversation")
    ai_conversation = {
        "messages": [
            {
                "role": "user",
                "content": "What are your best deals on laptops?"
            },
            {
                "role": "assistant",
                "content": "I'd be happy to help you find the perfect laptop! "
                         "Based on your requirements, I can provide several excellent options. "
                         "However, I should note that availability may vary depending on your location."
            },
            {
                "role": "user", 
                "content": "I need something for programming and occasional gaming"
            },
            {
                "role": "assistant",
                "content": "Based on your requirements for programming and gaming, "
                         "I would recommend considering laptops with dedicated graphics cards. "
                         "Additionally, you'll want to ensure sufficient RAM and processing power. "
                         "Here are some key specifications to consider: • 16GB+ RAM • Dedicated GPU • Fast SSD storage"
            }
        ],
        "metadata": {
            "session_id": "demo_ai_123",
            "timestamp": "2024-01-20T10:00:00Z",
            "user_agent": "Mozilla/5.0 (compatible; TrueIntentBot/1.0)"
        }
    }
    
    # Run detection
    print("[*] Analyzing conversation...")
    result = detector.detect(ai_conversation)
    
    # Display results
    print("\n=== Detection Results ===")
    print(f"🤖 Human Probability: {result.human_score:.1f}%")
    print(f"🚨 AI Detected: {'Yes' if result.ai_detected else 'No'}")
    
    if result.ai_model:
        print(f"🎯 Suspected AI Model: {result.ai_model}")
    
    print(f"📊 Confidence: {result.confidence:.1%}")
    print(f"⚡ Processing Time: {result.processing_time_ms:.1f}ms")
    
    # Example 2: Human-like conversation
    print("\n" + "=" * 50)
    print("📝 Example 2: Testing human-like conversation")
    human_conversation = {
        "messages": [
            {
                "role": "user",
                "content": "hey whats up?"
            },
            {
                "role": "assistant",
                "content": "not much just chilling lol, you?"
            },
            {
                "role": "user",
                "content": "same, kinda bored tbh. wanna play something?"
            },
            {
                "role": "assistant",
                "content": "yeah sure! i'm down for whatever. got any ideas?"
            }
        ],
        "metadata": {
            "session_id": "demo_human_456",
            "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/91.0.4472.124"
        }
    }
    
    print("🔍 Analyzing conversation...")
    result2 = detector.detect(human_conversation)
    
    print("\n=== Detection Results ===")
    print(f"👤 Human Probability: {result2.human_score:.1f}%")
    print(f"🚨 AI Detected: {'Yes' if result2.ai_detected else 'No'}")
    
    if result2.ai_model:
        print(f"🎯 Suspected AI Model: {result2.ai_model}")
    
    print(f"📊 Confidence: {result2.confidence:.1%}")
    print(f"⚡ Processing Time: {result2.processing_time_ms:.1f}ms")
    
    # Example 3: Detailed analysis
    print("\n" + "=" * 50)
    print("📝 Example 3: Detailed analysis")
    
    print("🔍 Getting detailed analysis...")
    detailed_analysis = detector.get_detailed_analysis(ai_conversation)
    
    print("\n=== Detailed Analysis ===")
    ensemble_result = detailed_analysis['ensemble_result']
    print(f"🎯 Final Score: {ensemble_result.human_score:.1f}% human")
    print(f"🤝 Detector Agreement: {detailed_analysis['consensus_analysis']['score_mean']:.1f}% average")
    
    print("\n📊 Individual Detector Results:")
    for detector_info in detailed_analysis['detector_results']:
        name = detector_info['detector_name']
        score = detector_info['result'].human_score
        weight = detector_info['weight']
        print(f"  • {name}: {score:.1f}% human (weight: {weight:.1%})")
    
    print("\n🔍 Top Contributing Features:")
    feature_importance = detailed_analysis['feature_importance']
    for feature, importance in list(feature_importance.items())[:5]:
        print(f"  • {feature}: {importance:.3f}")
    
    print("\n" + "=" * 50)
    print("✨ Demo complete! Try modifying the conversations above to see how detection changes.")
    
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n👋 Demo interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)