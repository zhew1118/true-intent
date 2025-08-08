"""
Ensemble classifier combining multiple detection methods
"""

import time
import numpy as np
from typing import Dict, List, Optional
from ..detectors.base import BaseDetector, VerificationResult


class EnsembleClassifier:
    """Combines multiple detectors using weighted voting"""
    
    def __init__(self, detectors: List[BaseDetector], weights: Optional[List[float]] = None):
        self.detectors = detectors
        
        # Default weights if not provided
        if weights is None:
            self.weights = [1.0 / len(detectors)] * len(detectors)
        else:
            if len(weights) != len(detectors):
                raise ValueError("Number of weights must match number of detectors")
            # Normalize weights
            total_weight = sum(weights)
            self.weights = [w / total_weight for w in weights]
        
        # Model confidence thresholds for final decision
        self.confidence_threshold = 0.7
        self.human_threshold = 50.0
    
    def detect(self, conversation: Dict) -> VerificationResult:
        """Run all detectors and combine results"""
        start_time = time.time()
        
        # Collect results from all detectors
        detector_results = []
        combined_features = {}
        total_processing_time = 0.0
        
        for detector in self.detectors:
            try:
                result = detector.detect(conversation)
                detector_results.append(result)
                
                # Combine features with detector prefix
                detector_name = detector.__class__.__name__.lower()
                for feature_name, feature_value in result.features.items():
                    prefixed_name = f"{detector_name}_{feature_name}"
                    combined_features[prefixed_name] = feature_value
                
                total_processing_time += result.processing_time
                
            except Exception as e:
                # Handle detector failures gracefully
                print(f"Warning: Detector {detector.__class__.__name__} failed: {e}")
                continue
        
        if not detector_results:
            # Fallback if all detectors failed
            return VerificationResult(
                human_score=50.0,
                ai_model=None,
                confidence=0.0,
                processing_time=0.0,
                features={}
            )
        
        # Combine human scores using weighted average
        weighted_human_score = 0.0
        weighted_confidence = 0.0
        
        for i, result in enumerate(detector_results):
            weight = self.weights[i] if i < len(self.weights) else (1.0 / len(detector_results))
            weighted_human_score += result.human_score * weight
            weighted_confidence += result.confidence * weight
        
        # Determine consensus AI model
        ai_model_votes = {}
        for result in detector_results:
            if result.ai_model:
                ai_model_votes[result.ai_model] = ai_model_votes.get(result.ai_model, 0) + 1
        
        # Select most voted AI model (if any)
        consensus_ai_model = None
        if ai_model_votes:
            consensus_ai_model = max(ai_model_votes, key=ai_model_votes.get)
            # Only use consensus if multiple detectors agree or confidence is high
            if ai_model_votes[consensus_ai_model] < 2 and weighted_confidence < 0.8:
                consensus_ai_model = None
        
        # Adjust final score based on detector agreement
        agreement_bonus = self._calculate_agreement_bonus(detector_results)
        final_human_score = min(100, max(0, weighted_human_score + agreement_bonus))
        
        # Adjust confidence based on detector agreement
        final_confidence = min(0.99, max(0.01, weighted_confidence * self._get_agreement_multiplier(detector_results)))
        
        # Add ensemble-specific features
        ensemble_features = {
            'ensemble_agreement': self._calculate_agreement_score(detector_results),
            'detector_count': len(detector_results),
            'consensus_strength': max(ai_model_votes.values()) / len(detector_results) if ai_model_votes else 0,
            **combined_features
        }
        
        processing_time = (time.time() - start_time) * 1000
        
        return VerificationResult(
            human_score=final_human_score,
            ai_model=consensus_ai_model,
            confidence=final_confidence,
            processing_time=processing_time,
            features=ensemble_features
        )
    
    def _calculate_agreement_score(self, results: List[VerificationResult]) -> float:
        """Calculate how much the detectors agree"""
        if len(results) < 2:
            return 1.0
        
        human_scores = [result.human_score for result in results]
        mean_score = np.mean(human_scores)
        
        # Calculate coefficient of variation (lower = more agreement)
        if mean_score > 0:
            cv = np.std(human_scores) / mean_score
            agreement = max(0, 1 - cv / 0.5)  # Normalize to 0-1
        else:
            agreement = 1.0 if np.std(human_scores) < 10 else 0.0
        
        return agreement
    
    def _calculate_agreement_bonus(self, results: List[VerificationResult]) -> float:
        """Calculate bonus/penalty based on detector agreement"""
        if len(results) < 2:
            return 0.0
        
        agreement_score = self._calculate_agreement_score(results)
        
        # High agreement gets a small bonus to confidence
        # Low agreement gets no penalty (diversity can be valuable)
        if agreement_score > 0.8:
            return 2.0  # Small bonus for high agreement
        else:
            return 0.0
    
    def _get_agreement_multiplier(self, results: List[VerificationResult]) -> float:
        """Get confidence multiplier based on agreement"""
        agreement_score = self._calculate_agreement_score(results)
        
        # High agreement increases confidence, low agreement reduces it
        if agreement_score > 0.8:
            return 1.2
        elif agreement_score > 0.6:
            return 1.0
        else:
            return 0.8
    
    def get_detailed_analysis(self, conversation: Dict) -> Dict:
        """Get detailed analysis from all detectors"""
        analysis = {
            'ensemble_result': None,
            'detector_results': [],
            'feature_importance': {},
            'consensus_analysis': {}
        }
        
        # Run ensemble detection
        ensemble_result = self.detect(conversation)
        analysis['ensemble_result'] = ensemble_result
        
        # Run individual detectors
        for detector in self.detectors:
            try:
                result = detector.detect(conversation)
                detector_info = {
                    'detector_name': detector.__class__.__name__,
                    'result': result,
                    'weight': self.weights[self.detectors.index(detector)]
                }
                analysis['detector_results'].append(detector_info)
            except Exception as e:
                print(f"Warning: Detector {detector.__class__.__name__} failed: {e}")
        
        # Analyze feature importance (simplified)
        analysis['feature_importance'] = self._analyze_feature_importance(analysis['detector_results'])
        
        # Consensus analysis
        analysis['consensus_analysis'] = self._analyze_consensus(analysis['detector_results'])
        
        return analysis
    
    def _analyze_feature_importance(self, detector_results: List[Dict]) -> Dict:
        """Analyze which features are most important across detectors"""
        feature_impacts = {}
        
        for detector_info in detector_results:
            result = detector_info['result']
            weight = detector_info['weight']
            
            # Simple heuristic: features that correlate with extreme scores are more important
            score_extremity = abs(result.human_score - 50) / 50  # 0-1 scale
            
            for feature_name in result.features:
                if feature_name not in feature_impacts:
                    feature_impacts[feature_name] = 0
                feature_impacts[feature_name] += score_extremity * weight
        
        # Sort by importance
        sorted_features = sorted(feature_impacts.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_features[:10])  # Top 10 most important features
    
    def _analyze_consensus(self, detector_results: List[Dict]) -> Dict:
        """Analyze consensus across detectors"""
        consensus = {
            'human_vote_count': 0,
            'ai_vote_count': 0,
            'ai_models_detected': {},
            'score_distribution': [],
            'confidence_levels': []
        }
        
        for detector_info in detector_results:
            result = detector_info['result']
            
            # Vote counting
            if result.human_score >= 50:
                consensus['human_vote_count'] += 1
            else:
                consensus['ai_vote_count'] += 1
            
            # AI model tracking
            if result.ai_model:
                model = result.ai_model
                if model not in consensus['ai_models_detected']:
                    consensus['ai_models_detected'][model] = 0
                consensus['ai_models_detected'][model] += 1
            
            # Score and confidence tracking
            consensus['score_distribution'].append(result.human_score)
            consensus['confidence_levels'].append(result.confidence)
        
        # Calculate statistics
        if consensus['score_distribution']:
            consensus['score_mean'] = np.mean(consensus['score_distribution'])
            consensus['score_std'] = np.std(consensus['score_distribution'])
            consensus['confidence_mean'] = np.mean(consensus['confidence_levels'])
        
        return consensus


class Detector:
    """Main entry point for the True Intent detection system"""
    
    def __init__(self, detector_weights: Optional[Dict[str, float]] = None):
        from ..detectors import PatternDetector, LinguisticDetector, BehavioralDetector
        
        # Initialize all detectors
        detectors = [
            PatternDetector(),
            LinguisticDetector(),
            BehavioralDetector()
        ]
        
        # Set up weights
        if detector_weights:
            weights = [
                detector_weights.get('pattern', 0.4),
                detector_weights.get('linguistic', 0.3),
                detector_weights.get('behavioral', 0.3)
            ]
        else:
            weights = [0.4, 0.3, 0.3]  # Default weights
        
        self.ensemble = EnsembleClassifier(detectors, weights)
    
    def detect(self, conversation: Dict) -> VerificationResult:
        """Main detection method"""
        return self.ensemble.detect(conversation)
    
    def analyze(self, conversation: Dict) -> VerificationResult:
        """Alias for detect method"""
        return self.detect(conversation)
    
    def get_detailed_analysis(self, conversation: Dict) -> Dict:
        """Get detailed analysis from all detectors"""
        return self.ensemble.get_detailed_analysis(conversation)