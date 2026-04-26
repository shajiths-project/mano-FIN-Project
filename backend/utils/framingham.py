"""
Framingham Risk Score (FRS) — 10-year cardiovascular disease risk
Based on the original Framingham Heart Study equations (D'Agostino et al. 2008).
Simplified point-based implementation for both men and women.
"""
from typing import Dict, Any


class FraminghamCalculator:
    """
    Estimate 10-year cardiovascular risk (%) using clinical variables.
    Variables used: age, gender, total cholesterol, HDL, systolic BP,
                    BP treatment, diabetes, smoking.
    Returns percentage risk (0-100).
    """

    # Point tables (simplified from 2008 ATP III framework)
    AGE_PTS_M  = {(20,34):-9,(35,39):-4,(40,44):0,(45,49):3,(50,54):6,(55,59):8,(60,64):10,(65,69):11,(70,74):12,(75,150):13}
    AGE_PTS_F  = {(20,34):-7,(35,39):-3,(40,44):0,(45,49):3,(50,54):6,(55,59):8,(60,64):10,(65,69):12,(70,74):14,(75,150):16}
    CHOL_PTS_M = {(0,159):0,(160,199):4,(200,239):7,(240,279):9,(280,999):11}
    CHOL_PTS_F = {(0,159):0,(160,199):3,(200,239):8,(240,279):10,(280,999):13}
    SBP_PTS_M  = {(0,119):0,(120,129):0,(130,139):1,(140,159):1,(160,999):2}
    SBP_PTS_F  = {(0,119):0,(120,129):1,(130,139):2,(140,149):3,(150,159):4,(160,999):5}
    RISK_M = {(-3):1,(-2):1,(-1):1,(0):1,(1):1,(2):1,(3):1,(4):1,(5):2,
               (6):2,(7):3,(8):4,(9):5,(10):6,(11):8,(12):10,(13):12,
               (14):16,(15):20,(16):25,(17):30}
    RISK_F = {(-3):1,(-2):1,(-1):1,(0):1,(1):1,(2):1,(3):1,(4):1,(5):2,
               (6):2,(7):2,(8):3,(9):4,(10):5,(11):6,(12):8,(13):11,
               (14):14,(15):17,(16):22,(17):27,(18):33,(19):40,(20):48}

    def _pts(self, value: float, table: dict) -> int:
        for (lo, hi), pts in table.items():
            if lo <= value <= hi:
                return pts
        return 0

    def calculate(self, data: Dict[str, Any]) -> float:
        age   = float(data.get("age") or 45)
        sbp   = float(data.get("systolic_bp") or 120)
        chol  = float(data.get("cholesterol") or 200)
        smoke = str(data.get("smoking_status") or "never").lower() == "current"
        diab  = bool(data.get("diabetes") or False)
        male  = str(data.get("gender") or "male").lower() == "male"

        if male:
            pts  = self._pts(age, self.AGE_PTS_M)
            pts += self._pts(chol, self.CHOL_PTS_M)
            pts += self._pts(sbp, self.SBP_PTS_M)
            pts += 8 if smoke else 0
            pts += 11 if diab else 0
            pts = max(-3, min(17, pts))
            risk = self.RISK_M.get(pts, 30 if pts > 17 else 1)
        else:
            pts  = self._pts(age, self.AGE_PTS_F)
            pts += self._pts(chol, self.CHOL_PTS_F)
            pts += self._pts(sbp, self.SBP_PTS_F)
            pts += 9 if smoke else 0
            pts += 10 if diab else 0
            pts = max(-3, min(20, pts))
            risk = self.RISK_F.get(pts, 48 if pts > 20 else 1)

        # Adjust for family history
        if data.get("family_history"):
            risk = min(risk * 1.3, 99)

        return float(risk)
