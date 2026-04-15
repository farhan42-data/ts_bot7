"""
RL Confidence Scorer
======================
Lightweight online-learning model that scores trade setups.
Uses a small neural network trained with policy gradient on trade outcomes.
Features are extracted from market context at signal time.

The scorer outputs a confidence value [0,1] for each potential trade.
It learns from completed trades: TP → positive reward, SL → negative reward.
"""
import numpy as np
import json
import os
import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class RLConfidenceScorer:
    """
    Online-learning trade confidence scorer.
    
    Uses a 2-layer neural network with sigmoid output.
    Trained via REINFORCE-style policy gradient on trade outcomes.
    """

    def __init__(
        self,
        feature_dim: int = 20,
        hidden_dim: int = 64,
        learning_rate: float = 0.001,
        gamma: float = 0.99,
        model_path: str = "models/rl_scorer.json",
    ):
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.lr = learning_rate
        self.gamma = gamma
        self.model_path = model_path

        # Initialize weights (Xavier init)
        scale1 = np.sqrt(2.0 / (feature_dim + hidden_dim))
        scale2 = np.sqrt(2.0 / (hidden_dim + 1))
        
        self.W1 = np.random.randn(feature_dim, hidden_dim) * scale1
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, 1) * scale2
        self.b2 = np.zeros(1)

        # Experience buffer for batch learning
        self.experience_buffer: List[Dict] = []
        self.trade_count = 0
        self.total_reward = 0.0
        
        # Running stats for feature normalization
        self.feature_mean = np.zeros(feature_dim)
        self.feature_var = np.ones(feature_dim)
        self.feature_count = 0

    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """Online normalization of features."""
        return (features - self.feature_mean) / (np.sqrt(self.feature_var) + 1e-8)

    def _update_running_stats(self, features: np.ndarray):
        """Update running mean/variance for feature normalization."""
        self.feature_count += 1
        delta = features - self.feature_mean
        self.feature_mean += delta / self.feature_count
        delta2 = features - self.feature_mean
        self.feature_var += (delta * delta2 - self.feature_var) / self.feature_count

    def _forward(self, features: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        """Forward pass returning confidence, hidden activations."""
        norm_feat = self._normalize_features(features)
        
        # Layer 1: ReLU
        z1 = norm_feat @ self.W1 + self.b1
        h1 = np.maximum(z1, 0)  # ReLU
        
        # Layer 2: Sigmoid
        z2 = h1 @ self.W2 + self.b2
        confidence = 1.0 / (1.0 + np.exp(-np.clip(z2[0], -10, 10)))
        
        return confidence, h1, norm_feat

    def score(self, features: np.ndarray) -> float:
        """
        Score a trade setup. Returns confidence in [0, 1].
        
        Parameters
        ----------
        features : np.ndarray of shape (feature_dim,)
            Market context features at signal time.
            
        Returns
        -------
        float : confidence score [0, 1]
        """
        if len(features) != self.feature_dim:
            # Pad or truncate
            padded = np.zeros(self.feature_dim)
            n = min(len(features), self.feature_dim)
            padded[:n] = features[:n]
            features = padded

        self._update_running_stats(features)
        confidence, _, _ = self._forward(features)
        return float(confidence)

    def record_trade(self, features: np.ndarray, outcome: float, metadata: dict = None):
        """
        Record a completed trade for learning.
        
        Parameters
        ----------
        features : np.ndarray
            Features at entry time.
        outcome : float
            Reward signal: +1 for TP, -1 for SL, scaled by RR.
        metadata : dict
            Optional trade metadata for logging.
        """
        if len(features) != self.feature_dim:
            padded = np.zeros(self.feature_dim)
            n = min(len(features), self.feature_dim)
            padded[:n] = features[:n]
            features = padded

        self.experience_buffer.append({
            "features": features.copy(),
            "outcome": outcome,
            "metadata": metadata or {},
        })
        self.trade_count += 1
        self.total_reward += outcome

        # Learn every 10 trades
        if len(self.experience_buffer) >= 10:
            self._learn_batch()

    def _learn_batch(self):
        """Train on accumulated experience buffer."""
        if not self.experience_buffer:
            return

        total_loss = 0.0
        
        for exp in self.experience_buffer:
            features = exp["features"]
            reward = exp["outcome"]
            
            # Forward pass
            confidence, h1, norm_feat = self._forward(features)
            
            # Policy gradient: if reward positive, increase confidence; if negative, decrease
            # d_loss/d_confidence = -reward * (1 if reward > 0 else 1) 
            # For sigmoid: d_confidence/d_z2 = confidence * (1 - confidence)
            
            # Target: push confidence toward 1 for positive outcomes, 0 for negative
            target = 1.0 if reward > 0 else 0.0
            error = confidence - target
            
            # Scale by magnitude of reward
            scale = min(abs(reward), 3.0)
            
            # Backward pass
            d_z2 = error * confidence * (1 - confidence) * scale
            
            # Gradients for W2, b2
            dW2 = h1.reshape(-1, 1) * d_z2
            db2 = np.array([d_z2])
            
            # Gradients for W1, b1
            d_h1 = (self.W2 * d_z2).flatten()
            d_z1 = d_h1 * (h1 > 0).astype(float)  # ReLU derivative
            dW1 = norm_feat.reshape(-1, 1) @ d_z1.reshape(1, -1)
            db1 = d_z1
            
            # Update weights
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1
            
            total_loss += error ** 2

        avg_loss = total_loss / len(self.experience_buffer)
        logger.debug(f"RL Scorer update: {len(self.experience_buffer)} trades, "
                     f"avg_loss={avg_loss:.4f}, total_reward={self.total_reward:.2f}")

        self.experience_buffer.clear()

    def save(self, path: str = None):
        """Save model weights to JSON."""
        path = path or self.model_path
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        
        state = {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
            "feature_mean": self.feature_mean.tolist(),
            "feature_var": self.feature_var.tolist(),
            "feature_count": self.feature_count,
            "trade_count": self.trade_count,
            "total_reward": self.total_reward,
        }
        
        with open(path, "w") as f:
            json.dump(state, f)
        logger.info(f"RL Scorer saved to {path} ({self.trade_count} trades learned)")

    def load(self, path: str = None):
        """Load model weights from JSON."""
        path = path or self.model_path
        if not os.path.exists(path):
            logger.info(f"No RL model found at {path}, starting fresh")
            return False
        
        with open(path, "r") as f:
            state = json.load(f)

        # V7.2: guard against dimension mismatch (e.g. old 24-dim file vs new 20-dim net)
        saved_W1 = np.array(state["W1"])
        if saved_W1.shape[0] != self.feature_dim:
            logger.warning(
                f"RL model dim mismatch: saved feature_dim={saved_W1.shape[0]}, "
                f"current feature_dim={self.feature_dim}. Starting fresh."
            )
            return False

        self.W1 = saved_W1
        self.b1 = np.array(state["b1"])
        self.W2 = np.array(state["W2"])
        self.b2 = np.array(state["b2"])
        self.feature_mean = np.array(state["feature_mean"])
        self.feature_var = np.array(state["feature_var"])
        self.feature_count = state["feature_count"]
        self.trade_count = state["trade_count"]
        self.total_reward = state["total_reward"]
        
        logger.info(f"RL Scorer loaded from {path} ({self.trade_count} trades)")
        return True

    def get_stats(self) -> dict:
        """Get scorer statistics."""
        return {
            "trades_seen": self.trade_count,
            "total_reward": round(self.total_reward, 2),
            "avg_reward": round(self.total_reward / max(self.trade_count, 1), 4),
            "buffer_size": len(self.experience_buffer),
            "feature_count": self.feature_count,
        }


def extract_rl_features(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    swing_trend: np.ndarray,
    internal_trend: np.ndarray,
    adx: np.ndarray,
    hist_vol: np.ndarray,
    zone_position: float,
    zone_class: int,
    fvg_bull_active: int,
    fvg_bear_active: int,
    ob_bull_active: int,
    ob_bear_active: int,
    liq_above_count: int,
    liq_below_count: int,
    bar_index: int,
    direction: int,  # +1 long, -1 short
    strategy_type: int,  # 0=sweep, 1=fvg_retrace, 2=ob_bounce
    risk_reward: float,
    displacement_size: float = 0.0,
) -> np.ndarray:
    """
    Extract features for the RL confidence scorer at trade entry time.
    
    Returns a feature vector of shape (24,).
    """
    n = len(close)
    i = min(bar_index, n - 1)
    
    # Price momentum features
    if i >= 20:
        mom_5 = (close[i] - close[i-5]) / (close[i-5] + 1e-8)
        mom_20 = (close[i] - close[i-20]) / (close[i-20] + 1e-8)
    else:
        mom_5 = mom_20 = 0.0
    
    # Volatility features
    atr_norm = atr[i] / (close[i] + 1e-8) if i < len(atr) else 0.0
    vol = hist_vol[i] if i < len(hist_vol) else 0.0
    
    # Trend alignment with direction
    s_trend = swing_trend[i] if i < len(swing_trend) else 0
    i_trend = internal_trend[i] if i < len(internal_trend) else 0
    trend_align = 1.0 if (direction > 0 and s_trend > 0) or (direction < 0 and s_trend < 0) else 0.0
    internal_align = 1.0 if (direction > 0 and i_trend > 0) or (direction < 0 and i_trend < 0) else 0.0
    
    # ADX (trend strength)
    adx_val = adx[i] / 100.0 if i < len(adx) else 0.0
    
    # Recent bar features
    if i >= 3:
        recent_range = np.mean(high[i-3:i+1] - low[i-3:i+1]) / (atr[i] + 1e-8)
        recent_body = np.mean(np.abs(close[i-3:i+1] - close[max(0,i-4):i])) / (atr[i] + 1e-8) if i >= 4 else 0
    else:
        recent_range = recent_body = 0.0
    
    features = np.array([
        direction,                          # 0: trade direction
        strategy_type / 2.0,               # 1: strategy type (normalized)
        risk_reward / 5.0,                 # 2: target RR (normalized)
        displacement_size,                 # 3: displacement strength
        trend_align,                       # 4: swing trend alignment
        internal_align,                    # 5: internal trend alignment
        adx_val,                           # 6: trend strength
        atr_norm * 100,                    # 7: normalized ATR
        vol * 100,                         # 8: historical volatility
        mom_5 * 100,                       # 9: 5-bar momentum
        mom_20 * 100,                      # 10: 20-bar momentum
        zone_position,                     # 11: position in range [0,1]
        zone_class / 1.0,                  # 12: zone class
        # V7.2: dropped FVG/OB slots (were 13-16, always zero for TS strategy)
        liq_above_count / 20.0,            # 13: liquidity above
        liq_below_count / 20.0,            # 14: liquidity below
        recent_range,                      # 15: recent range vs ATR
        recent_body,                       # 16: recent body vs ATR
        s_trend,                           # 17: swing trend raw
        i_trend,                           # 18: internal trend raw
        float(i >= 1000),                  # 19: warmup indicator
    ], dtype=np.float64)
    
    return features
