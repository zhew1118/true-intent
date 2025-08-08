"""
Linguistic analysis detector for AI agent verification
"""

import time
import re
import math
from typing import Dict, List, Optional
from collections import Counter, defaultdict
import numpy as np
from .base import BaseDetector, VerificationResult


class LinguisticDetector(BaseDetector):
    """Detect AI agents through linguistic analysis"""
    
    def __init__(self):
        super().__init__()
        
        # Common function words that vary between AI and humans
        self.function_words = {
            'articles': ['a', 'an', 'the'],
            'prepositions': ['in', 'on', 'at', 'by', 'for', 'with', 'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'up', 'down', 'out', 'off', 'over', 'under'],
            'pronouns': ['i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their'],
            'conjunctions': ['and', 'or', 'but', 'so', 'because', 'although', 'while', 'if', 'when', 'where', 'how', 'why'],
            'modals': ['can', 'could', 'may', 'might', 'must', 'shall', 'should', 'will', 'would']
        }
        
        # AI-specific vocabulary patterns
        self.ai_vocabulary = {
            'hedging': ['perhaps', 'possibly', 'potentially', 'likely', 'probably', 'generally', 'typically', 'usually', 'often', 'sometimes'],
            'formal': ['however', 'furthermore', 'additionally', 'consequently', 'therefore', 'nevertheless', 'moreover', 'specifically', 'particularly'],
            'helping': ['assist', 'provide', 'ensure', 'facilitate', 'enable', 'optimize', 'enhance', 'support', 'recommend', 'suggest'],
            'technical': ['algorithm', 'process', 'method', 'approach', 'technique', 'system', 'framework', 'structure', 'implementation', 'optimization']
        }
        
        # Human-specific patterns
        self.human_vocabulary = {
            'emotional': ['love', 'hate', 'amazing', 'awesome', 'terrible', 'annoying', 'frustrated', 'excited', 'worried', 'scared'],
            'informal': ['yeah', 'nah', 'gonna', 'wanna', 'gotta', 'kinda', 'sorta', 'dunno', 'yep', 'nope'],
            'slang': ['cool', 'awesome', 'sick', 'dope', 'lit', 'fire', 'trash', 'weird', 'crazy', 'insane'],
            'intensifiers': ['super', 'really', 'very', 'extremely', 'totally', 'absolutely', 'completely', 'utterly']
        }
    
    def calculate_entropy(self, text: str) -> float:
        """Calculate Shannon entropy of the text"""
        if not text:
            return 0.0
            
        # Count character frequencies
        char_counts = Counter(text.lower())
        total_chars = len(text)
        
        # Calculate entropy
        entropy = 0.0
        for count in char_counts.values():
            probability = count / total_chars
            if probability > 0:
                entropy -= probability * math.log2(probability)
                
        return entropy
    
    def calculate_perplexity_proxy(self, text: str) -> float:
        """Calculate a proxy for perplexity using word frequencies"""
        words = re.findall(r'\b\w+\b', text.lower())
        if len(words) < 2:
            return 0.0
            
        word_counts = Counter(words)
        total_words = len(words)
        
        # Calculate log probability sum
        log_prob_sum = 0.0
        for word, count in word_counts.items():
            prob = count / total_words
            log_prob_sum += count * math.log(prob)
            
        # Approximate perplexity
        perplexity_proxy = math.exp(-log_prob_sum / total_words)
        return perplexity_proxy
    
    def analyze_vocabulary_distribution(self, text: str) -> Dict:
        """Analyze vocabulary patterns"""
        words = re.findall(r'\b\w+\b', text.lower())
        if not words:
            return {'ai_vocab_ratio': 0, 'human_vocab_ratio': 0, 'formal_ratio': 0, 'function_word_ratio': 0}
        
        total_words = len(words)
        word_set = set(words)
        
        # Count AI vocabulary
        ai_words = 0
        for category, vocab_list in self.ai_vocabulary.items():
            ai_words += sum(words.count(word) for word in vocab_list)
        
        # Count human vocabulary
        human_words = 0
        for category, vocab_list in self.human_vocabulary.items():
            human_words += sum(words.count(word) for word in vocab_list)
        
        # Count function words
        function_words = 0
        for category, vocab_list in self.function_words.items():
            function_words += sum(words.count(word) for word in vocab_list)
        
        # Count formal words specifically
        formal_words = sum(words.count(word) for word in self.ai_vocabulary['formal'])
        
        return {
            'ai_vocab_ratio': ai_words / total_words,
            'human_vocab_ratio': human_words / total_words,
            'formal_ratio': formal_words / total_words,
            'function_word_ratio': function_words / total_words,
            'unique_word_ratio': len(word_set) / total_words
        }
    
    def analyze_sentence_complexity(self, text: str) -> Dict:
        """Analyze sentence structure complexity"""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return {'avg_sentence_length': 0, 'sentence_complexity': 0, 'subordinate_ratio': 0}
        
        sentence_lengths = []
        subordinate_count = 0
        
        for sentence in sentences:
            words = re.findall(r'\b\w+\b', sentence)
            sentence_lengths.append(len(words))
            
            # Count subordinate clauses (rough approximation)
            subordinate_indicators = ['that', 'which', 'who', 'where', 'when', 'because', 'although', 'while', 'if']
            subordinate_count += sum(1 for indicator in subordinate_indicators if indicator in sentence.lower())
        
        avg_length = np.mean(sentence_lengths) if sentence_lengths else 0
        complexity = np.var(sentence_lengths) if len(sentence_lengths) > 1 else 0
        subordinate_ratio = subordinate_count / len(sentences) if sentences else 0
        
        return {
            'avg_sentence_length': avg_length,
            'sentence_complexity': complexity,
            'subordinate_ratio': subordinate_ratio
        }
    
    def analyze_repetition_patterns(self, messages: List[Dict]) -> Dict:
        """Analyze repetitive patterns that might indicate AI"""
        if not messages:
            return {'phrase_repetition': 0, 'structure_repetition': 0}
        
        # Extract phrases (2-4 word combinations)
        all_phrases = []
        structures = []
        
        for message in messages:
            content = message.get('content', '')
            words = re.findall(r'\b\w+\b', content.lower())
            
            # Extract 2-4 word phrases
            for i in range(len(words) - 1):
                for length in [2, 3, 4]:
                    if i + length <= len(words):
                        phrase = ' '.join(words[i:i+length])
                        all_phrases.append(phrase)
            
            # Analyze sentence structures (simplified)
            sentences = re.split(r'[.!?]+', content)
            for sentence in sentences:
                if sentence.strip():
                    # Simple structure analysis: start words + length
                    sentence_words = re.findall(r'\b\w+\b', sentence.lower())
                    if sentence_words:
                        structure = f"{sentence_words[0]}_{len(sentence_words)}"
                        structures.append(structure)
        
        # Calculate repetition ratios
        phrase_counter = Counter(all_phrases)
        structure_counter = Counter(structures)
        
        repeated_phrases = sum(1 for count in phrase_counter.values() if count > 1)
        repeated_structures = sum(1 for count in structure_counter.values() if count > 1)
        
        total_phrases = len(all_phrases)
        total_structures = len(structures)
        
        return {
            'phrase_repetition': repeated_phrases / total_phrases if total_phrases > 0 else 0,
            'structure_repetition': repeated_structures / total_structures if total_structures > 0 else 0
        }
    
    def detect(self, conversation: Dict) -> VerificationResult:
        """Detect AI based on linguistic analysis"""
        start_time = time.time()
        
        messages = conversation.get('messages', [])
        all_text = ' '.join([msg.get('content', '') for msg in messages])
        
        if not all_text.strip():
            return VerificationResult(
                human_score=50.0,
                ai_model=None,
                confidence=0.0,
                processing_time=0.0,
                features={}
            )
        
        # Extract base features
        base_features = self.extract_features(conversation)
        
        # Calculate linguistic metrics
        entropy = self.calculate_entropy(all_text)
        perplexity_proxy = self.calculate_perplexity_proxy(all_text)
        vocab_features = self.analyze_vocabulary_distribution(all_text)
        complexity_features = self.analyze_sentence_complexity(all_text)
        repetition_features = self.analyze_repetition_patterns(messages)
        
        # Combine all features
        features = {
            **base_features,
            'entropy': entropy,
            'perplexity_proxy': perplexity_proxy,
            **vocab_features,
            **complexity_features,
            **repetition_features
        }
        
        # Calculate human score based on linguistic features
        human_score = 50.0  # Start neutral
        
        # High entropy suggests more human-like variety
        if entropy > 4.0:  # Typical human text entropy
            human_score += 15
        elif entropy < 3.0:  # Very low entropy might suggest AI
            human_score -= 10
        
        # AI vocabulary tends to reduce human score
        human_score -= vocab_features['ai_vocab_ratio'] * 100
        human_score += vocab_features['human_vocab_ratio'] * 80
        
        # Formal language suggests AI
        human_score -= vocab_features['formal_ratio'] * 60
        
        # Very consistent sentence structures might suggest AI
        if complexity_features['sentence_complexity'] < 2.0:  # Very consistent
            human_score -= 10
        
        # High repetition might suggest AI templates
        human_score -= repetition_features['phrase_repetition'] * 30
        human_score -= repetition_features['structure_repetition'] * 20
        
        # Ensure score is in valid range
        human_score = max(0, min(100, human_score))
        
        # Calculate confidence based on feature strength
        confidence_factors = [
            abs(entropy - 3.5) / 3.5,  # Distance from neutral entropy
            vocab_features['ai_vocab_ratio'] + vocab_features['human_vocab_ratio'],
            repetition_features['phrase_repetition'] + repetition_features['structure_repetition']
        ]
        confidence = min(0.95, max(0.1, np.mean(confidence_factors)))
        
        processing_time = (time.time() - start_time) * 1000
        
        # Determine AI model if score suggests AI
        ai_model = None
        if human_score < 40:
            # Simple heuristic based on vocabulary patterns
            if vocab_features['formal_ratio'] > 0.05:
                ai_model = "GPT-4"  # Tends to be more formal
            elif vocab_features['ai_vocab_ratio'] > 0.03:
                ai_model = "Claude"  # Tends to use helping language
            else:
                ai_model = "Unknown AI"
        
        return VerificationResult(
            human_score=human_score,
            ai_model=ai_model,
            confidence=confidence,
            processing_time=processing_time,
            features=features
        )