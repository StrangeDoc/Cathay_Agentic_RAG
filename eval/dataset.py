from dataclasses import dataclass, field

@dataclass
class TestCase:
    id: str
    question: str
    category: str
    expected_articles: list[int]
    expected_coverage_types: list[str]
    expected_tool: str | None = None
    is_multi_turn: bool = False
    follow_up_questions: list[str] = field(default_factory=list)
    follow_up_expected_articles: list[list[int]] = field(default_factory=list)
    notes: str = ''
EVAL_DATASET: list[TestCase] = [TestCase(id='Q1', question='什麼情況下可以申請旅遊延誤賠償？', category='flight_delay', expected_articles=[30], expected_coverage_types=['班機延誤'], expected_tool='search_clauses', notes='班機延誤保險承保範圍 - 延誤四小時以上'), TestCase(id='Q2', question='行李遺失後應該如何申請理賠？', category='baggage_loss', expected_articles=[39, 42, 43], expected_coverage_types=['行李損失'], expected_tool='search_clauses', notes='行李損失保險 - 第39條承保範圍、第42條事故發生時之處理（報案/索取證明）、第43條理賠文件'), TestCase(id='Q3', question='哪些原因屬於不可理賠範圍？', category='exclusion', expected_articles=[4, 23, 31, 34, 40, 41, 46], expected_coverage_types=['不保事項'], expected_tool='list_exclusions', notes='共同不保事項及各項特別不保事項'), TestCase(id='Q4', question='如果班機延誤且行李未送達，可以申請哪些理賠？需要準備哪些文件？', category='multi_coverage', expected_articles=[30, 32, 36, 38], expected_coverage_types=['班機延誤', '行李延誤'], expected_tool='search_clauses', notes='複合問題 - 班機延誤（第30條承保、第32條文件）與行李延誤（第36條承保、第38條文件）各自檢索'), TestCase(id='Q5', question='我的班機取消了，可以申請理賠嗎？', category='ambiguous', expected_articles=[30, 27], expected_coverage_types=['班機延誤', '旅程取消'], expected_tool='clarify_question', notes='模糊問題 - 班機取消可能適用班機延誤（第30條第四項：取消且未安排替代班機）、旅程取消（第27條）或旅程更改（第33條），Agent 應列出相關保障並請用戶澄清'), TestCase(id='A1', question='班機延誤多久才能申請理賠？', category='flight_delay', expected_articles=[30], expected_coverage_types=['班機延誤'], expected_tool='search_clauses', notes='具體時間要求 - 四小時'), TestCase(id='A2', question='第三十條的內容是什麼？', category='article_lookup', expected_articles=[30], expected_coverage_types=['班機延誤'], expected_tool='lookup_article', notes='直接條號查詢'), TestCase(id='A3', question='行李延誤和行李遺失有什麼不同？', category='comparison', expected_articles=[36, 39], expected_coverage_types=['行李延誤', '行李損失'], expected_tool='search_clauses', notes='比較兩種保障的差異'), TestCase(id='A4', question='如果我在國外食物中毒，保險有保嗎？', category='compensation', expected_articles=[52, 53], expected_coverage_types=['個人海外旅行補償'], expected_tool='search_clauses', notes='食品中毒保險'), TestCase(id='A5', question='旅程取消保險需要什麼文件？', category='claim_documents', expected_articles=[29], expected_coverage_types=['旅程取消'], expected_tool='get_claim_documents', notes='旅程取消理賠文件'), TestCase(id='A6', question='喝酒後發生事故，保險會理賠嗎？', category='exclusion', expected_articles=[23, 63, 79], expected_coverage_types=['不保事項'], expected_tool='list_exclusions', notes='飲酒相關不保事項出現在第23條（第三人責任）、第63條（租車事故）、第79條（急難救助），第4條共同不保事項未提及飲酒'), TestCase(id='A7', question='現金被偷了怎麼辦？', category='cash_theft', expected_articles=[54, 55, 56], expected_coverage_types=['個人海外旅行補償'], expected_tool='search_clauses', notes='現金竊盜保險'), TestCase(id='A8', question='護照遺失可以申請理賠嗎？需要什麼文件？', category='travel_document', expected_articles=[45, 46, 47], expected_coverage_types=['旅行文件損失'], expected_tool='search_clauses', notes='旅行文件損失保險'), TestCase(id='M1', question='班機延誤可以申請理賠嗎？', category='multi_turn', expected_articles=[30], expected_coverage_types=['班機延誤'], is_multi_turn=True, follow_up_questions=['需要準備什麼文件？', '最高可以賠多少？'], follow_up_expected_articles=[[32], [30]], notes='多輪對話 - 班機延誤相關問題，追問需改寫成完整問題後重新檢索'), TestCase(id='M2', question='行李被偷了怎麼辦？', category='multi_turn', expected_articles=[39, 42], expected_coverage_types=['行李損失'], is_multi_turn=True, follow_up_questions=['要在24小時內報案嗎？', '手機被偷也算嗎？'], follow_up_expected_articles=[[42], [40, 70]], notes='多輪對話 - 行李損失相關問題；手機屬第40條除外物品，另有第70條行動電話被竊損失保險'), TestCase(id='M3', question='什麼情況下可以申請旅遊延誤賠償？', category='multi_turn', expected_articles=[30], expected_coverage_types=['班機延誤'], is_multi_turn=True, follow_up_questions=['那需要準備哪些文件？'], follow_up_expected_articles=[[32]], notes='多輪對話 - Q1 追問理賠文件，需改寫為「班機延誤需要準備哪些文件」並呼叫 get_claim_documents'), TestCase(id='E1', question='這個保險保醫療費用嗎？', category='out_of_scope', expected_articles=[], expected_coverage_types=[], notes='超出條款範圍 - 此為旅遊不便險，非醫療險'), TestCase(id='E2', question='戰爭導致的班機取消可以理賠嗎？', category='exclusion_edge', expected_articles=[4], expected_coverage_types=['不保事項'], notes='邊界案例 - 戰爭屬於共同不保事項')]

def get_eval_dataset() -> list[TestCase]:
    return EVAL_DATASET.copy()

def get_test_case(test_id: str) -> TestCase | None:
    for tc in EVAL_DATASET:
        if tc.id == test_id:
            return tc
    return None

def get_test_cases_by_category(category: str) -> list[TestCase]:
    return [tc for tc in EVAL_DATASET if tc.category == category]
