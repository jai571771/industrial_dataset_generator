from src.loader import ConfigLoader
from src.state_engine import StateEngine
from src.sensor_engine import SensorEngine
from src.context_engine import ContextEngine
from src.rule_engine import RuleEngine
from src.feature_engineering import FeatureEngineer
from pathlib import Path

loader = ConfigLoader(Path("excel/Industrial_Safety_Dataset_Architecture.xlsx"))
loader.load_all()

state_engine = StateEngine(loader, seed=42)
sensor_engine = SensorEngine(loader, state_engine, seed=42)
context_engine = ContextEngine(loader, state_engine, seed=42)
rule_engine = RuleEngine(loader)
fe = FeatureEngineer()

all_states = [f"PS{i:03d}" for i in range(1, 24)]
for state in all_states:
    state_engine.current_bf_state_id = state
    state_engine.current_co_state_id = state
    state_engine.bf_remaining_duration = 100
    state_engine.co_remaining_duration = 100
    
    safeties = []
    for step in range(20):
        state_engine.step()
        sensors = sensor_engine.step()
        contexts = context_engine.step(step)
        
        # Rule evaluation
        rule_res = rule_engine.evaluate(sensors, contexts)
        
        # Feature engineering
        row = {
            "BF_State_ID": state,
            "CO_State_ID": state,
            "BF_State_Name": "Test",
            "CO_State_Name": "Test",
            "BF_State_Risk": 0.0,
            "CO_State_Risk": 0.0,
        }
        row.update(sensors)
        row.update({
            "Shift_Type": contexts["Shift_Type"],
            "Worker_Count": contexts["Worker_Count"],
            "PPE_Compliance": contexts["PPE_Compliance"],
            "Maintenance_Active": contexts["Maintenance_Active"],
            "Permit_Type": contexts["Permit_Type"],
            "CCTV_Event": contexts["CCTV_Event"],
            "Ambient_Temp": contexts["Ambient_Temp"],
            "Gas_Test_Completed": contexts["Gas_Test_Completed"],
        })
        row.update(rule_res["triggered_rules"])
        res = fe.step(row)
        safeties.append(res["Safety_Index"])
    
    print(f"State: {state} | Safeties: Min={min(safeties):.2f}, Max={max(safeties):.2f}, Avg={sum(safeties)/len(safeties):.2f}")
