"""
Base detector class for AI agent verification
"""

import time
from typing import Dict, List, Optional
from dataclasses import dataclass
import numpy as np
import re


@dataclass
class VerificationResult:
    """Result of AI agent verification"""
    human_score: float  # 0-100 probability of human
    ai_model: Optional[str]  # Detected AI model if any
    confidence: float  # Confidence in the detection
    processing_time: float  # Time taken in ms
    features: Dict  # Features used for detection
    ai_detected: bool = False  # Whether AI was detected

    def __post_init__(self):
        self.ai_detected = self.human_score < 50.0


class BaseDetector:
    """Base class for all detection methods"""
    
    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold
        
    def extract_features(self, conversation: Dict) -> Dict:
        """Extract features from conversation"""
        features = {}
        messages = conversation.get('messages', [])
        
        # Basic features
        features['message_count'] = len(messages)
        
        if messages:
            message_lengths = [len(m.get('content', '')) for m in messages]
            features['avg_response_length'] = np.mean(message_lengths)
            features['max_response_length'] = max(message_lengths)
            features['min_response_length'] = min(message_lengths)
            features['response_length_variance'] = np.var(message_lengths)
        else:
            features['avg_response_length'] = 0
            features['max_response_length'] = 0
            features['min_response_length'] = 0
            features['response_length_variance'] = 0
            
        # Timing features
        if 'timestamps' in conversation:
            features.update(self._analyze_timing(conversation['timestamps']))
            
        # Linguistic features
        features.update(self._analyze_language(messages))
        
        return features
    
    def _analyze_timing(self, timestamps: List[str]) -> Dict:
        """Analyze timing patterns"""
        # AI agents often have consistent response times
        # Humans have more variation
        timing_features = {}
        
        if len(timestamps) > 1:
            # Convert timestamps to intervals if they're strings
            try:
                if isinstance(timestamps[0], str):
                    from datetime import datetime
                    parsed_times = [datetime.fromisoformat(ts.replace('Z', '+00:00')) for ts in timestamps]
                    intervals = [(parsed_times[i+1] - parsed_times[i]).total_seconds() 
                               for i in range(len(parsed_times)-1)]
                else:
                    intervals = timestamps
                
                timing_features['response_time_variance'] = np.var(intervals) if len(intervals) > 1 else 0
                timing_features['avg_response_time'] = np.mean(intervals)
                timing_features['max_response_time'] = max(intervals)
                timing_features['min_response_time'] = min(intervals)
                
                # AI agents often respond very quickly and consistently
                quick_responses = sum(1 for t in intervals if t < 2.0)  # Less than 2 seconds
                timing_features['quick_response_ratio'] = quick_responses / len(intervals)
                
            except Exception:
                timing_features['response_time_variance'] = 0
                timing_features['avg_response_time'] = 0
                timing_features['quick_response_ratio'] = 0
        else:
            timing_features['response_time_variance'] = 0
            timing_features['avg_response_time'] = 0
            timing_features['quick_response_ratio'] = 0
        
        return timing_features
    
    def _analyze_language(self, messages: List[Dict]) -> Dict:
        """Analyze linguistic patterns"""
        linguistic_features = {}
        
        if not messages:
            return {
                'total_words': 0,
                'avg_words_per_message': 0,
                'unique_word_ratio': 0,
                'punctuation_ratio': 0,
                'capitalization_ratio': 0
            }
        
        all_text = ' '.join([msg.get('content', '') for msg in messages])
        
        # Word-level analysis
        words = re.findall(r'\b\w+\b', all_text.lower())
        linguistic_features['total_words'] = len(words)
        linguistic_features['avg_words_per_message'] = len(words) / len(messages) if messages else 0
        linguistic_features['unique_word_ratio'] = len(set(words)) / len(words) if words else 0
        
        # Punctuation analysis
        punctuation_count = len(re.findall(r'[.!?;:,]', all_text))
        linguistic_features['punctuation_ratio'] = punctuation_count / len(all_text) if all_text else 0
        
        # Capitalization analysis
        capital_count = sum(1 for c in all_text if c.isupper())
        linguistic_features['capitalization_ratio'] = capital_count / len(all_text) if all_text else 0
        
        # Sentence structure
        sentences = re.split(r'[.!?]+', all_text)
        sentence_lengths = [len(s.split()) for s in sentences if s.strip()]
        if sentence_lengths:
            linguistic_features['avg_sentence_length'] = np.mean(sentence_lengths)
            linguistic_features['sentence_length_variance'] = np.var(sentence_lengths)
        else:
            linguistic_features['avg_sentence_length'] = 0
            linguistic_features['sentence_length_variance'] = 0
        
        return linguistic_features
    
    def detect(self, conversation: Dict) -> VerificationResult:
        """Main detection method - to be implemented by subclasses"""
        start_time = time.time()
        
        # Extract features
        features = self.extract_features(conversation)
        
        # Placeholder logic - subclasses should implement actual detection
        human_score = 75.0  # Default neutral score
        
        processing_time = (time.time() - start_time) * 1000
        
        return VerificationResult(
            human_score=human_score,
            ai_model=None,
            confidence=0.5,
            processing_time=processing_time,
            features=features
        )