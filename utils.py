risk_mapping = {
    1: 'Low Risk',
    2: 'Moderate Risk',
    3: 'High Risk',
    4: 'Severe Risk',
    5: 'Critical Risk'
}

def get_risk_label(level):
    return risk_mapping.get(level, 'Unknown')
