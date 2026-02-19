import pandas as pd
import re
import json
from typing import List, Dict

class ScholarshipTagger:
    def __init__(self):
        self.level_keywords = {
            "undergraduate": ["bachelor", "undergraduate"],
            "masters": ["master", "msc", "ma", "postgraduate"],
            "phd": ["phd", "doctorate", "doctoral"],
        }
        self.area_keywords = {
            "stem": ["engineering", "technology", "science", "math", "informatics", "data"],
            "medicine": ["medical", "health", "medicine"],
            "arts": ["arts", "humanities", "music", "design"],
            "economics": ["business", "economics", "social sciences"]
        }
        self.region_keywords = {
            "germany": ["germany", "deutschland"],
            "europe": ["europe", "eu"]
        }
        self.type_keywords = {
            "research": ["research", "project"],
            "study": ["study", "course"]
        }

    def preprocess_text(self, text: str) -> str:
        if pd.isna(text): return ""
        return " ".join(str(text).lower().split())

    def detect_tags(self, text: str, keyword_dict: Dict[str, List[str]]) -> List[str]:
        text_normalized = self.preprocess_text(text)
        detected_tags = []
        for tag, keywords in keyword_dict.items():
            if any(kw in text_normalized for kw in keywords):
                detected_tags.append(tag)
        return detected_tags if detected_tags else ['any']

    def extract_amount_range(self, amount_str: str) -> Dict[str, int]:
        if pd.isna(amount_str): return {'min': 0, 'max': 0}
        numbers = re.findall(r'(\d{3,4})', str(amount_str).replace(',', ''))
        amounts = [int(n) for n in numbers] if numbers else [0]
        return {'min': min(amounts), 'max': max(amounts)}

    def tag_all_scholarships(self, df: pd.DataFrame) -> pd.DataFrame:
        def tag_row(row):
            full_text = f"{row['title']} {row.get('description','')}"
            return pd.Series({
                'levels': self.detect_tags(full_text, self.level_keywords),
                'areas': self.detect_tags(full_text, self.area_keywords),
                'regions': self.detect_tags(row.get('country',''), self.region_keywords),
                'types': self.detect_tags(full_text, self.type_keywords),
                'amount_min': self.extract_amount_range(row.get('amount',''))['min'],
                'amount_max': self.extract_amount_range(row.get('amount',''))['max']
            })
        
        tag_df = df.apply(tag_row, axis=1)
        return pd.concat([df, tag_df], axis=1)

# Usage
if __name__ == "__main__":
    df = pd.read_csv('scholarships_expanded.csv')
    tagger = ScholarshipTagger()
    df_tagged = tagger.tag_all_scholarships(df)
    df_tagged.to_csv('scholarships_tagged.csv', index=False)
    print("Tagging complete.")