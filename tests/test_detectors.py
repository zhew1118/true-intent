"""
Tests for detector components
"""

import pytest
import time
from src.detectors.base import BaseDetector, VerificationResult
from src.detectors.pattern_detector import PatternDetector
from src.detectors.linguistic_detector import LinguisticDetector
from src.detectors.behavioral_detector import BehavioralDetector


class TestBaseDetector:
    """Tests for the base detector class"""
    
    def test_base_detector_initialization(self):
        """Test base detector can be initialized"""
        detector = BaseDetector()
        assert detector.threshold == 0.7
        
        detector_custom = BaseDetector(threshold=0.8)
        assert detector_custom.threshold == 0.8
    
    def test_extract_features_empty_conversation(self):
        """Test feature extraction with empty conversation"""
        detector = BaseDetector()
        features = detector.extract_features({})
        
        assert features['message_count'] == 0
        assert features['avg_response_length'] == 0
    
    def test_extract_features_basic_conversation(self):
        """Test feature extraction with basic conversation"""
        detector = BaseDetector()
        conversation = {
            'messages': [
                {'content': 'Hello'},
                {'content': 'Hi there!'},
                {'content': 'How are you today?'}
            ]
        }
        
        features = detector.extract_features(conversation)
        
        assert features['message_count'] == 3
        assert features['avg_response_length'] > 0
        assert features['max_response_length'] == len('How are you today?')
        assert features['min_response_length'] == len('Hello')
    
    def test_analyze_timing_with_timestamps(self):
        """Test timing analysis with timestamps"""
        detector = BaseDetector()
        timestamps = [
            '2024-01-01T10:00:00Z',
            '2024-01-01T10:00:05Z',
            '2024-01-01T10:00:12Z'
        ]
        
        timing_features = detector._analyze_timing(timestamps)
        
        assert 'response_time_variance' in timing_features
        assert 'avg_response_time' in timing_features
        assert timing_features['avg_response_time'] > 0
    
    def test_analyze_language_basic(self):
        """Test basic language analysis"""
        detector = BaseDetector()
        messages = [
            {'content': 'Hello, how are you?'},
            {'content': 'I am doing great today!'}
        ]
        
        linguistic_features = detector._analyze_language(messages)
        
        assert 'total_words' in linguistic_features
        assert 'avg_words_per_message' in linguistic_features
        assert 'unique_word_ratio' in linguistic_features
        assert linguistic_features['total_words'] > 0
    
    def test_detect_returns_verification_result(self):
        """Test that detect method returns VerificationResult"""
        detector = BaseDetector()
        conversation = {'messages': [{'content': 'test'}]}
        
        result = detector.detect(conversation)
        
        assert isinstance(result, VerificationResult)
        assert 0 <= result.human_score <= 100
        assert 0 <= result.confidence <= 1
        assert result.processing_time >= 0


class TestPatternDetector:
    """Tests for the pattern detector"""
    
    def test_pattern_detector_initialization(self):
        """Test pattern detector initializes correctly"""
        detector = PatternDetector()
        assert 'gpt4' in detector.ai_patterns
        assert 'claude' in detector.ai_patterns
        assert len(detector.compiled_ai_patterns) > 0
    
    def test_detect_ai_patterns_gpt4(self):
        """Test detection of GPT-4 patterns"""
        detector = PatternDetector()
        text = "I'd be happy to help you with your question."
        
        matches = detector.detect_ai_patterns(text)
        
        assert 'gpt4' in matches
        assert matches['gpt4'] > 0
    
    def test_detect_human_patterns(self):
        """Test detection of human patterns"""
        detector = PatternDetector()
        text = "I think this is awesome! LOL, my experience has been great."
        
        count = detector.detect_human_patterns(text)
        
        assert count > 0
    
    def test_analyze_response_structure(self):
        """Test response structure analysis"""
        detector = PatternDetector()
        messages = [
            {'content': 'First, let me explain. Second, here are some options:\n• Option A\n• Option B'},
            {'content': 'Here are the steps:\n1. Do this\n2. Do that'}
        ]
        
        features = detector.analyze_response_structure(messages)
        
        assert 'structured_responses' in features
        assert 'bullet_points' in features
        assert 'numbered_lists' in features
        assert features['bullet_points'] > 0
        assert features['numbered_lists'] > 0
    
    def test_detect_ai_conversation(self):
        """Test detection with AI-like conversation"""
        detector = PatternDetector()
        conversation = {
            'messages': [
                {'content': "I'd be happy to help you with this question."},
                {'content': "Based on my training, here are some suggestions: • Option 1 • Option 2"},
                {'content': "I should note that I'm an AI assistant designed to help."}
            ]
        }
        
        result = detector.detect(conversation)
        
        assert result.human_score < 50  # Should detect as AI
        assert result.ai_model is not None
        assert result.confidence > 0.3
    
    def test_detect_human_conversation(self):
        """Test detection with human-like conversation"""
        detector = PatternDetector()
        conversation = {
            'messages': [
                {'content': "Hey, I think this is really cool!"},
                {'content': "Yeah, my experience has been awesome so far."},
                {'content': "Honestly, I love it when things work well. LOL"}
            ]
        }
        
        result = detector.detect(conversation)
        
        assert result.human_score > 50  # Should detect as human


class TestLinguisticDetector:
    """Tests for the linguistic detector"""
    
    def test_linguistic_detector_initialization(self):
        """Test linguistic detector initializes correctly"""
        detector = LinguisticDetector()
        assert 'articles' in detector.function_words
        assert 'hedging' in detector.ai_vocabulary
        assert 'emotional' in detector.human_vocabulary
    
    def test_calculate_entropy(self):
        """Test entropy calculation"""
        detector = LinguisticDetector()
        
        # High entropy text (varied characters)
        high_entropy_text = "abcdefghijklmnopqrstuvwxyz"
        entropy_high = detector.calculate_entropy(high_entropy_text)
        
        # Low entropy text (repeated characters)
        low_entropy_text = "aaaaaaaaaaaaaaaaaaaaaaaaaa"
        entropy_low = detector.calculate_entropy(low_entropy_text)
        
        assert entropy_high > entropy_low
        assert entropy_high > 0
        assert entropy_low >= 0
    
    def test_calculate_perplexity_proxy(self):
        """Test perplexity proxy calculation"""
        detector = LinguisticDetector()
        
        # Varied vocabulary
        varied_text = "the quick brown fox jumps over the lazy dog"
        perplexity_varied = detector.calculate_perplexity_proxy(varied_text)
        
        # Repeated vocabulary
        repeated_text = "the the the the the the the the"
        perplexity_repeated = detector.calculate_perplexity_proxy(repeated_text)
        
        assert perplexity_varied > perplexity_repeated
    
    def test_analyze_vocabulary_distribution(self):
        """Test vocabulary distribution analysis"""
        detector = LinguisticDetector()
        
        # AI-like text
        ai_text = "I would recommend that you consider this approach. However, it's important to note that this method may be more effective."
        ai_features = detector.analyze_vocabulary_distribution(ai_text)
        
        # Human-like text
        human_text = "This is awesome! I love it when things work great. Really excited about this!"
        human_features = detector.analyze_vocabulary_distribution(human_text)
        
        assert 'ai_vocab_ratio' in ai_features
        assert 'human_vocab_ratio' in human_features
        assert ai_features['ai_vocab_ratio'] >= human_features['ai_vocab_ratio']
        assert human_features['human_vocab_ratio'] >= ai_features['human_vocab_ratio']
    
    def test_analyze_sentence_complexity(self):
        """Test sentence complexity analysis"""
        detector = LinguisticDetector()
        
        complex_text = "Although this is complicated, we can understand it because it has multiple clauses that are interconnected."
        simple_text = "This is simple. It works well. Good job."
        
        complex_features = detector.analyze_sentence_complexity(complex_text)
        simple_features = detector.analyze_sentence_complexity(simple_text)
        
        assert 'avg_sentence_length' in complex_features
        assert 'subordinate_ratio' in complex_features
        assert complex_features['avg_sentence_length'] > simple_features['avg_sentence_length']
    
    def test_detect_ai_linguistic_patterns(self):
        """Test detection of AI linguistic patterns"""
        detector = LinguisticDetector()
        conversation = {
            'messages': [
                {'content': "I would recommend that you consider this approach. However, it's important to note that this solution may be more effective in your specific situation."},
                {'content': "Based on the information provided, I can assist you with optimizing this process. Generally speaking, this technique is often utilized in similar scenarios."},
            ]
        }
        
        result = detector.detect(conversation)
        
        assert result.human_score < 60  # Should lean toward AI detection
        assert 'entropy' in result.features
        assert 'ai_vocab_ratio' in result.features


class TestBehavioralDetector:
    """Tests for the behavioral detector"""
    
    def test_behavioral_detector_initialization(self):
        """Test behavioral detector initializes correctly"""
        detector = BehavioralDetector()
        assert 'response_time' in detector.human_behavior_ranges
        assert 'consistent_timing' in detector.ai_indicators
    
    def test_analyze_response_timing_with_timestamps(self):
        """Test response timing analysis with timestamps"""
        detector = BehavioralDetector()
        messages = [
            {'content': 'Hello', 'timestamp': '2024-01-01T10:00:00Z'},
            {'content': 'Hi there', 'timestamp': '2024-01-01T10:00:03Z'},
            {'content': 'How are you?', 'timestamp': '2024-01-01T10:00:08Z'}
        ]
        
        features = detector.analyze_response_timing(messages)
        
        assert 'avg_response_time' in features
        assert 'response_time_variance' in features
        assert 'instant_response_ratio' in features
        assert features['avg_response_time'] > 0
    
    def test_analyze_session_patterns(self):
        """Test session pattern analysis"""
        detector = BehavioralDetector()
        conversation = {
            'messages': [
                {'content': 'Hello'},
                {'content': 'Hi'},
                {'content': 'How are you?'}
            ],
            'metadata': {
                'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'session_id': 'abc123def456'
            }
        }
        
        features = detector.analyze_session_patterns(conversation)
        
        assert 'estimated_duration' in features
        assert 'messages_per_minute' in features
        assert 'user_agent_human_score' in features
        assert features['user_agent_human_score'] > 0.5  # Should detect human browser
    
    def test_analyze_user_agent_bot(self):
        """Test user agent analysis for bot detection"""
        detector = BehavioralDetector()
        
        bot_agent = "python-requests/2.28.1 bot crawler"
        human_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        
        bot_score = detector._analyze_user_agent(bot_agent)
        human_score = detector._analyze_user_agent(human_agent)
        
        assert bot_score < human_score
        assert human_score > 0.5
        assert bot_score < 0.5
    
    def test_analyze_interaction_patterns(self):
        """Test interaction pattern analysis"""
        detector = BehavioralDetector()
        
        # Complex human-like interactions
        human_messages = [
            {'content': 'What do you think about this?'},
            {'content': 'You mentioned earlier that it might work.'},
            {'content': 'Can you explain that part again?'}
        ]
        
        # Simple AI-like interactions
        simple_messages = [
            {'content': 'Hello'},
            {'content': 'Goodbye'}
        ]
        
        human_features = detector.analyze_interaction_patterns(human_messages)
        simple_features = detector.analyze_interaction_patterns(simple_messages)
        
        assert human_features['interaction_complexity'] > simple_features['interaction_complexity']
        assert 'question_ratio' in human_features
        assert 'follow_up_ratio' in human_features
    
    def test_detect_instant_responses(self):
        """Test detection of instant AI responses"""
        detector = BehavioralDetector()
        conversation = {
            'messages': [
                {'content': 'Hello', 'timestamp': '2024-01-01T10:00:00.000Z'},
                {'content': 'Hi there', 'timestamp': '2024-01-01T10:00:00.100Z'},  # 100ms response
                {'content': 'How are you?', 'timestamp': '2024-01-01T10:00:00.200Z'}  # 100ms response
            ]
        }
        
        result = detector.detect(conversation)
        
        assert result.human_score < 50  # Should detect as AI due to instant responses
        assert 'instant_response_ratio' in result.features
        assert result.features['instant_response_ratio'] > 0.5


class TestIntegration:
    """Integration tests across components"""
    
    def test_all_detectors_process_same_conversation(self):
        """Test that all detectors can process the same conversation"""
        conversation = {
            'messages': [
                {'content': "I'd be happy to help you with this question.", 'timestamp': '2024-01-01T10:00:00Z'},
                {'content': "Based on my analysis, here are some recommendations.", 'timestamp': '2024-01-01T10:00:01Z'},
                {'content': "I should mention that this approach is typically effective.", 'timestamp': '2024-01-01T10:00:02Z'}
            ],
            'metadata': {'session_id': 'test123'}
        }
        
        pattern_detector = PatternDetector()
        linguistic_detector = LinguisticDetector()
        behavioral_detector = BehavioralDetector()
        
        pattern_result = pattern_detector.detect(conversation)
        linguistic_result = linguistic_detector.detect(conversation)
        behavioral_result = behavioral_detector.detect(conversation)
        
        # All should return valid results
        assert isinstance(pattern_result, VerificationResult)
        assert isinstance(linguistic_result, VerificationResult)
        assert isinstance(behavioral_result, VerificationResult)
        
        # All should detect this as AI-like
        assert pattern_result.human_score < 60
        assert linguistic_result.human_score < 60
        assert behavioral_result.human_score < 60


if __name__ == "__main__":
    pytest.main([__file__, "-v"])