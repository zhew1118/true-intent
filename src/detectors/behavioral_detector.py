"""
Behavioral analysis detector for AI agent verification
"""

import time
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import numpy as np
from .base import BaseDetector, VerificationResult


class BehavioralDetector(BaseDetector):
    """Detect AI agents through behavioral analysis"""
    
    def __init__(self):
        super().__init__()
        
        # Typical human vs AI behavior patterns
        self.human_behavior_ranges = {
            'response_time': (2.0, 30.0),  # seconds - humans typically 2-30 seconds
            'session_duration': (60.0, 3600.0),  # seconds - 1min to 1 hour
            'messages_per_minute': (0.5, 5.0),  # messages per minute
            'typing_speed': (20, 80),  # words per minute
            'pause_variation': (0.5, 3.0)  # coefficient of variation in pauses
        }
        
        self.ai_indicators = {
            'consistent_timing': 0.1,  # Very low variation in response times
            'instant_responses': 0.5,  # < 0.5 seconds consistently
            'perfect_availability': 24,  # Available 24/7
            'no_breaks': 2.0,  # No breaks longer than 2 hours
            'high_throughput': 10.0  # > 10 messages per minute
        }
    
    def analyze_response_timing(self, messages: List[Dict]) -> Dict:
        """Analyze response timing patterns"""
        timing_features = {}
        
        if len(messages) < 2:
            return {
                'avg_response_time': 0,
                'response_time_variance': 0,
                'instant_response_ratio': 0,
                'consistent_timing_score': 0
            }
        
        # Extract timestamps and calculate intervals
        timestamps = []
        for message in messages:
            timestamp = message.get('timestamp')
            if timestamp:
                try:
                    if isinstance(timestamp, str):
                        # Parse ISO format timestamp
                        dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                    else:
                        dt = timestamp
                    timestamps.append(dt)
                except Exception:
                    continue
        
        if len(timestamps) < 2:
            # Fallback to simulated timing if no timestamps
            return self._analyze_simulated_timing(messages)
        
        # Calculate response intervals
        intervals = []
        for i in range(1, len(timestamps)):
            interval = (timestamps[i] - timestamps[i-1]).total_seconds()
            if 0 < interval < 3600:  # Valid interval (0 to 1 hour)
                intervals.append(interval)
        
        if not intervals:
            return self._analyze_simulated_timing(messages)
        
        avg_response_time = np.mean(intervals)
        response_variance = np.var(intervals)
        
        # Count instant responses (< 0.5 seconds)
        instant_responses = sum(1 for t in intervals if t < 0.5)
        instant_ratio = instant_responses / len(intervals)
        
        # Measure consistency (low variance = more AI-like)
        if avg_response_time > 0:
            coefficient_of_variation = np.sqrt(response_variance) / avg_response_time
            consistent_score = max(0, 1 - coefficient_of_variation)  # Higher = more consistent
        else:
            consistent_score = 1.0
        
        timing_features = {
            'avg_response_time': avg_response_time,
            'response_time_variance': response_variance,
            'instant_response_ratio': instant_ratio,
            'consistent_timing_score': consistent_score
        }
        
        return timing_features
    
    def _analyze_simulated_timing(self, messages: List[Dict]) -> Dict:
        """Analyze timing when no timestamps are available"""
        # Simulate timing based on message characteristics
        message_count = len(messages)
        
        # Estimate response times based on message length and complexity
        estimated_times = []
        for message in messages:
            content = message.get('content', '')
            words = len(content.split())
            
            # Estimate: 1 word per 0.5 seconds + base thinking time
            estimated_time = max(1.0, words * 0.5 + np.random.normal(3.0, 1.0))
            estimated_times.append(max(0.5, estimated_time))
        
        return {
            'avg_response_time': np.mean(estimated_times) if estimated_times else 5.0,
            'response_time_variance': np.var(estimated_times) if len(estimated_times) > 1 else 2.0,
            'instant_response_ratio': 0.0,  # No instant responses in simulation
            'consistent_timing_score': 0.5  # Neutral
        }
    
    def analyze_session_patterns(self, conversation: Dict) -> Dict:
        """Analyze session-level behavioral patterns"""
        messages = conversation.get('messages', [])
        metadata = conversation.get('metadata', {})
        
        session_features = {}
        
        # Session duration analysis
        if len(messages) >= 2:
            # Estimate session duration from message count
            estimated_duration = len(messages) * 30  # Assume 30 seconds per exchange
            session_features['estimated_duration'] = estimated_duration
        else:
            session_features['estimated_duration'] = 60  # Default 1 minute
        
        # Message frequency
        duration_minutes = session_features['estimated_duration'] / 60
        session_features['messages_per_minute'] = len(messages) / max(1, duration_minutes)
        
        # User agent analysis (if available)
        user_agent = metadata.get('user_agent', '')
        session_features['user_agent_human_score'] = self._analyze_user_agent(user_agent)
        
        # Session ID analysis
        session_id = metadata.get('session_id', '')
        session_features['session_id_entropy'] = self._calculate_session_entropy(session_id)
        
        # IP/device consistency (if available)
        session_features['device_consistency'] = self._analyze_device_consistency(metadata)
        
        return session_features
    
    def _analyze_user_agent(self, user_agent: str) -> float:
        """Analyze user agent for human vs bot indicators"""
        if not user_agent:
            return 0.5  # Neutral
        
        user_agent_lower = user_agent.lower()
        
        # Bot indicators
        bot_indicators = ['bot', 'crawler', 'spider', 'scraper', 'automated', 'curl', 'wget', 'python-requests']
        bot_score = sum(1 for indicator in bot_indicators if indicator in user_agent_lower)
        
        # Human browser indicators
        human_indicators = ['mozilla', 'chrome', 'safari', 'firefox', 'edge', 'webkit']
        human_score = sum(1 for indicator in human_indicators if indicator in user_agent_lower)
        
        # Normalize to 0-1 score (higher = more human)
        if bot_score + human_score == 0:
            return 0.5
        
        return human_score / (human_score + bot_score)
    
    def _calculate_session_entropy(self, session_id: str) -> float:
        """Calculate entropy of session ID (random IDs suggest automation)"""
        if not session_id:
            return 0.5
        
        # Simple entropy calculation
        char_counts = {}
        for char in session_id:
            char_counts[char] = char_counts.get(char, 0) + 1
        
        total_chars = len(session_id)
        entropy = 0.0
        
        for count in char_counts.values():
            prob = count / total_chars
            if prob > 0:
                entropy -= prob * np.log2(prob)
        
        # Normalize to 0-1 (higher entropy suggests more random/automated)
        max_entropy = np.log2(min(len(char_counts), total_chars))
        return entropy / max_entropy if max_entropy > 0 else 0.5
    
    def _analyze_device_consistency(self, metadata: Dict) -> float:
        """Analyze device/network consistency"""
        # Placeholder for device fingerprinting analysis
        # In a real implementation, this would check:
        # - IP address patterns
        # - Screen resolution
        # - Browser capabilities
        # - Time zone consistency
        
        consistency_score = 0.7  # Default assumption of human consistency
        
        # Check for suspicious metadata patterns
        if 'screen_resolution' in metadata:
            resolution = metadata['screen_resolution']
            if resolution in ['1920x1080', '1366x768', '1024x768']:  # Common bot resolutions
                consistency_score -= 0.2
        
        return max(0.0, min(1.0, consistency_score))
    
    def analyze_interaction_patterns(self, messages: List[Dict]) -> Dict:
        """Analyze patterns in how the user interacts"""
        if not messages:
            return {'interaction_complexity': 0, 'follow_up_ratio': 0, 'context_awareness': 0}
        
        interaction_features = {}
        
        # Measure interaction complexity
        question_count = 0
        follow_up_count = 0
        context_references = 0
        
        for i, message in enumerate(messages):
            content = message.get('content', '').lower()
            
            # Count questions
            if '?' in content or any(word in content for word in ['what', 'how', 'why', 'when', 'where', 'who']):
                question_count += 1
            
            # Count follow-ups (messages that reference previous content)
            if i > 0 and any(word in content for word in ['you said', 'you mentioned', 'earlier', 'before', 'that']):
                follow_up_count += 1
            
            # Count context awareness
            if any(word in content for word in ['this', 'that', 'it', 'they', 'these', 'those']):
                context_references += 1
        
        total_messages = len(messages)
        interaction_features = {
            'question_ratio': question_count / total_messages,
            'follow_up_ratio': follow_up_count / max(1, total_messages - 1),
            'context_reference_ratio': context_references / total_messages,
            'interaction_complexity': (question_count + follow_up_count + context_references) / total_messages
        }
        
        return interaction_features
    
    def detect(self, conversation: Dict) -> VerificationResult:
        """Detect AI based on behavioral analysis"""
        start_time = time.time()
        
        messages = conversation.get('messages', [])
        
        if not messages:
            return VerificationResult(
                human_score=50.0,
                ai_model=None,
                confidence=0.0,
                processing_time=0.0,
                features={}
            )
        
        # Extract base features
        base_features = self.extract_features(conversation)
        
        # Analyze behavioral patterns
        timing_features = self.analyze_response_timing(messages)
        session_features = self.analyze_session_patterns(conversation)
        interaction_features = self.analyze_interaction_patterns(messages)
        
        # Combine all features
        features = {
            **base_features,
            **timing_features,
            **session_features,
            **interaction_features
        }
        
        # Calculate human score based on behavioral indicators
        human_score = 60.0  # Start slightly positive for humans
        
        # Timing analysis
        avg_response_time = timing_features.get('avg_response_time', 5.0)
        if avg_response_time < 0.5:  # Too fast suggests AI
            human_score -= 30
        elif avg_response_time < 2.0:  # Still quite fast
            human_score -= 15
        elif avg_response_time > 30.0:  # Very slow might also suggest AI in some contexts
            human_score -= 5
        
        # Consistency penalty (AI tends to be more consistent)
        consistent_score = timing_features.get('consistent_timing_score', 0.5)
        if consistent_score > 0.9:  # Very consistent
            human_score -= 20
        
        # Instant response penalty
        instant_ratio = timing_features.get('instant_response_ratio', 0)
        human_score -= instant_ratio * 40
        
        # Session behavior analysis
        messages_per_minute = session_features.get('messages_per_minute', 1.0)
        if messages_per_minute > 5.0:  # Too many messages per minute
            human_score -= 25
        
        # User agent analysis
        user_agent_score = session_features.get('user_agent_human_score', 0.5)
        human_score += (user_agent_score - 0.5) * 30  # Adjust based on user agent
        
        # Interaction complexity (humans tend to have more complex interactions)
        interaction_complexity = interaction_features.get('interaction_complexity', 0.3)
        if interaction_complexity < 0.2:  # Very simple interactions
            human_score -= 15
        else:
            human_score += min(10, interaction_complexity * 20)
        
        # Ensure score is in valid range
        human_score = max(0, min(100, human_score))
        
        # Calculate confidence based on feature reliability
        confidence_factors = [
            1.0 if timing_features.get('avg_response_time', 0) > 0 else 0.3,
            session_features.get('user_agent_human_score', 0.5),
            min(1.0, interaction_features.get('interaction_complexity', 0) * 2)
        ]
        confidence = min(0.9, max(0.2, np.mean(confidence_factors)))
        
        processing_time = (time.time() - start_time) * 1000
        
        # Determine AI model based on behavioral patterns
        ai_model = None
        if human_score < 40:
            if instant_ratio > 0.5:
                ai_model = "High-Speed AI"
            elif consistent_score > 0.8:
                ai_model = "Consistent AI"
            else:
                ai_model = "Behavioral AI"
        
        return VerificationResult(
            human_score=human_score,
            ai_model=ai_model,
            confidence=confidence,
            processing_time=processing_time,
            features=features
        )