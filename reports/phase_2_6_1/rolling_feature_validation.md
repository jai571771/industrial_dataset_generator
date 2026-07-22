# Rolling Feature Dependency Audit

## 1. Audit Objective
Verify whether rolling process averages and gradients (e.g. `BF_CO_roll_avg_30`) utilize future information (centered/lookahead windows) or past observations only.

## 2. Code Implementation Inspection
The rolling calculation uses a lookback window on the historical steps list:
```python
sensor_history = [step.get(sensor, 0.0) for step in self.history]
slice_vals = sensor_history[-effective_W:]
avg_val = sum(slice_vals) / effective_W
```
Because `self.history` is built step-by-step sequentially, `sensor_history[-effective_W:]` represents a window looking back from the current step into the past.

## 3. Window Behavior Analysis
- **Window Type**: Backward-looking (causal) simple moving average / gradient.
- **Centered Windows**: NO. No future values are centered in the window.
- **Future Lookahead**: NO. No forward-looking observations are indexed.

## 4. Verdict
**Decision**: **KEEP**
- **Justification**: All rolling statistics are strictly causal, relying exclusively on past and current observations. They are valid for real-time edge deployment.