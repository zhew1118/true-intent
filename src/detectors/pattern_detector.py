"""
Pattern-based detection for known AI models
"""

import re
import time
from typing import Dict, List, Set
from .base import BaseDetector, VerificationResult


class PatternDetector(BaseDetector):
    """Detect known AI patterns and signatures"""
    
    def __init__(self):
        super().__init__()
        
        # Common AI phrases and patterns
        self.ai_patterns = {
            'gpt4': [
                r"I understand you're (?:asking|looking|inquiring) (?:about|for)",
                r"I'd be happy to help(?:\s+(?:you|with))?",
                r"As an AI (?:language model|assistant)",
                r"I don't have personal experiences?",
                r"I can(?:'t| not) (?:access|browse|remember|recall)",
                r"Let me (?:help|assist|explain)",
                r"Here's what I (?:can tell you|know|found)",
                r"(?:However|Additionally|Furthermore), (?:it's worth noting|I should mention)",
                r"I'm (?:designed|programmed|built) to",
                r"I don't have the ability to",
                r"Based on (?:my training|the information)",
                r"I should (?:note|mention|clarify) that"
            ],
            'claude': [
                r"I appreciate your question",
                r"Let me break this down",
                r"To clarify",
                r"I should note that",
                r"It's worth mentioning",
                r"From my (?:understanding|perspective)",
                r"I'd be glad to help",
                r"Here's my (?:take|analysis|thoughts?)",
                r"I notice that",
                r"It seems like",
                r"I'd recommend",
                r"In my view"
            ],
            'gemini': [
                r"Based on (?:the information|what I know)",
                r"Here's what I found",
                r"According to",
                r"Let me explain",
                r"I can help you with",
                r"From what I understand",
                r"It appears that",
                r"I believe",
                r"In general",
                r"Typically",
                r"Usually",
                r"Generally speaking"
            ],
            'chatgpt': [
                r"I'm (?:sorry|afraid) (?:I can't|but I cannot)",
                r"I'm an AI created by OpenAI",
                r"I don't have real-time",
                r"My knowledge cutoff",
                r"I can't (?:browse|access) the internet",
                r"I'd be happy to help you",
                r"Here are some (?:suggestions|options|ideas)",
                r"Would you like me to"
            ],
            'generic_ai': [
                r"I (?:am|'m) (?:an AI|artificial intelligence|a bot|a chatbot)",
                r"I don't have (?:feelings|emotions|personal opinions)",
                r"I (?:can't|cannot) (?:feel|experience|remember)",
                r"I'm (?:not capable|unable) (?:of|to)",
                r"My (?:programming|training|algorithms?)",
                r"I (?:was|am) (?:designed|created|built|programmed)",
                r"I don't have access to",
                r"I'm here to (?:help|assist)"
            ]
        }
        
        # Phrases that are more likely to be human
        self.human_indicators = [
            r"(?:I|i) (?:feel|think|believe|guess|suppose|reckon)",
            r"(?:In my opinion|IMO|IMHO)",
            r"(?:I've|i've) (?:been|seen|heard|experienced|tried)",
            r"(?:My|my) (?:experience|friend|family|boss|coworker)",
            r"(?:Actually|honestly|frankly|personally)",
            r"(?:Ugh|wow|omg|lol|haha|hmm)",
            r"(?:I|i) (?:hate|love|like|dislike) (?:it |that )?when",
            r"(?:Last|yesterday|today) I",
            r"(?:I|i)'(?:m|ve|ll|d) (?:definitely|probably|maybe)",
            r"(?:Dude|man|bro),",
            r"(?:I|i) (?:dunno|don't know|have no idea)",
            r"(?:I|i)'m (?:confused|lost|stuck|frustrated)"
        ]
        
        # Compile patterns for efficiency
        self.compiled_ai_patterns = {}
        for model, patterns in self.ai_patterns.items():
            self.compiled_ai_patterns[model] = [re.compile(p, re.IGNORECASE) for p in patterns]
            
        self.compiled_human_patterns = [re.compile(p, re.IGNORECASE) for p in self.human_indicators]
    
    def detect_ai_patterns(self, text: str) -> Dict[str, int]:
        """Check for AI-specific patterns"""
        results = {}
        
        for model, patterns in self.compiled_ai_patterns.items():
            count = 0
            for pattern in patterns:
                matches = len(pattern.findall(text))
                count += matches
            results[model] = count
            
        return results
    
    def detect_human_patterns(self, text: str) -> int:
        """Check for human-specific patterns"""
        count = 0
        for pattern in self.compiled_human_patterns:
            matches = len(pattern.findall(text))
            count += matches
        return count
    
    def analyze_response_structure(self, messages: List[Dict]) -> Dict:
        """Analyze structure patterns that indicate AI"""
        features = {}
        
        if not messages:
            return {'structured_responses': 0, 'bullet_points': 0, 'numbered_lists': 0}
        
        structured_count = 0
        bullet_count = 0
        numbered_count = 0
        
        for message in messages:
            content = message.get('content', '')
            
            # Check for structured responses (common in AI)
            if re.search(r'(?:first|second|third|finally)[,:]\s', content, re.IGNORECASE):
                structured_count += 1
            if re.search(r"(?:here are|here's) (?:some|a few|several)", content, re.IGNORECASE):
                structured_count += 1
                
            # Count bullet points and numbered lists
            bullet_matches = len(re.findall(r'^\s*[•\-\*]\s', content, re.MULTILINE))
            numbered_matches = len(re.findall(r'^\s*\d+\.\s', content, re.MULTILINE))
            
            bullet_count += bullet_matches
            numbered_count += numbered_matches
        
        features['structured_responses'] = structured_count
        features['bullet_points'] = bullet_count
        features['numbered_lists'] = numbered_count
        features['avg_structure_per_message'] = (structured_count + bullet_count + numbered_count) / len(messages)
        
        return features
    
    def detect(self, conversation: Dict) -> VerificationResult:
        """Detect based on pattern matching"""
        start_time = time.time()
        
        # Combine all messages
        messages = conversation.get('messages', [])
        all_text = ' '.join([msg.get('content', '') for msg in messages])
        
        # Extract base features
        base_features = self.extract_features(conversation)
        
        # Check AI patterns
        ai_pattern_matches = self.detect_ai_patterns(all_text)
        
        # Check human patterns
        human_pattern_count = self.detect_human_patterns(all_text)
        
        # Analyze response structure
        structure_features = self.analyze_response_structure(messages)
        
        # Combine all features
        features = {
            **base_features,
            'ai_pattern_matches': ai_pattern_matches,
            'human_pattern_count': human_pattern_count,
            **structure_features
        }
        
        # Determine most likely AI model
        max_ai_matches = max(ai_pattern_matches.values()) if ai_pattern_matches else 0
        detected_model = None
        if max_ai_matches > 0:
            detected_model = max(ai_pattern_matches, key=ai_pattern_matches.get)
        
        # Calculate human probability
        total_ai_patterns = sum(ai_pattern_matches.values())
        
        # Base score starts neutral
        human_score = 50.0
        
        # Reduce score for AI patterns (each pattern reduces by 8 points)
        human_score -= min(total_ai_patterns * 8, 40)
        
        # Increase score for human patterns (each pattern adds 5 points)
        human_score += min(human_pattern_count * 5, 25)
        
        # Reduce score for overly structured responses (AI tendency)
        structure_penalty = (structure_features['structured_responses'] * 5 + 
                           structure_features['bullet_points'] * 2 +
                           structure_features['numbered_lists'] * 3)
        human_score -= min(structure_penalty, 20)
        
        # Ensure score is in valid range
        human_score = max(0, min(100, human_score))
        
        # Calculate confidence based on pattern strength
        confidence = min(0.95, max(0.1, (total_ai_patterns + human_pattern_count) * 0.1))
        
        processing_time = (time.time() - start_time) * 1000
        
        return VerificationResult(
            human_score=human_score,
            ai_model=detected_model,
            confidence=confidence,
            processing_time=processing_time,
            features=features
        )