"""Hand-written eval questions: the types CUAD labels can't generate automatically.

Run:  uv run python eval/build_manual.py   ->  writes eval/manual_questions.jsonl

Every gold span is checked against the parsed contract text, so a typo can't silently make a
question unanswerable. To add a question: append to QUESTIONS, rerun, then `uv run arag eval-seed --force`.

Question types:
  exact_term   the question contains an exact string (amount, section number, defined term).
               Dense embeddings are fuzzy on these, while BM25 matches them exactly. Expect hybrid to win here.
  multi_hop    answering needs 2+ pieces of evidence that point to each other (a definition that
               refers to a section; a clause that refers to another clause; a person -> their contract).
  out_of_scope the corpus does not contain the answer. The correct behaviour is to abstain.
               Some ask about clauses CUAD's lawyers confirmed are ABSENT from a contract.
"""

import sys
from pathlib import Path

from adaptive_rag.evaluation.dataset import EvalQuestion, Gold, save_questions
from adaptive_rag.evaluation.matching import find_page, normalize
from adaptive_rag.ingest.parse import doc_id_from_path, parse_pdf

PDF_DIR = Path("data/cuad/pdfs")

# (id, type, question, [(company_prefix, exact span), ...], reference answer)
QUESTIONS = [
    # ---------------- exact_term ----------------
    (
        "m_exact_01",
        "exact_term",
        "Which agreement sets a base year total annual Franchise Fee of $98,196?",
        [
            (
                "RgcResources",
                "the total annual Franchise Fee to be paid to the three localities in aggregate is $98,196 for calendar year 2016",
            )
        ],
        "The RGC Resources (Roanoke Gas) franchise agreement with the Town of Vinton.",
    ),
    (
        "m_exact_02",
        "exact_term",
        "Which contract caps out-of-pocket appearance expenses at One Thousand Dollars ($1,000) per day?",
        [
            (
                "Bizzingo",
                "which expenses shall not exceed One Thousand Dollars ($1,000) per day unless Theismann receives prior written approval from Bizzingo",
            )
        ],
        "The Bizzingo endorsement agreement with Theismann, unless Bizzingo gives prior written approval.",
    ),
    (
        "m_exact_03",
        "exact_term",
        "What does Section 3.3.2 of the Kitov Pharma manufacturing agreement require?",
        [
            (
                "Kitov",
                "All Kitov purchase orders are subject to confirmation in writing by Dexcel, which confirmation shall be delivered by e-mail within ten (10) Working Days of Dexcel’s receipt of each purchase order",
            )
        ],
        "Kitov purchase orders must be confirmed in writing by Dexcel by e-mail within 10 Working Days of receipt.",
    ),
    (
        "m_exact_04",
        "exact_term",
        "Which franchise agreement charges a renewal fee of Ten Thousand Dollars ($10,000)?",
        [
            (
                "Soupman",
                "You shall pay us a renewal fee in the sum of Ten Thousand Dollars ($10,000) for the right to renew this Agreement",
            )
        ],
        "The Soupman franchise agreement (Section 3.2.5).",
    ),
    (
        "m_exact_05",
        "exact_term",
        "Which agreement requires insurance of no less than $5,000,000 per individual claim and $10,000,000 in the aggregate?",
        [
            (
                "Kitov",
                "but in no event less than $5,000,000 per individual claim and $10,000,000 in the aggregate",
            )
        ],
        "The Kitov Pharma manufacturing (supply) agreement with Dexcel.",
    ),
    (
        "m_exact_06",
        "exact_term",
        "What is the Annual Minimum Guarantee in the Zynga and WPT content license agreement?",
        [
            (
                "AlliedEsports",
                "Zynga will pay WPT three million U.S. dollars ($3,000,000) per year according to the following schedule",
            )
        ],
        "$3,000,000 per year, paid in $1.5M installments on a fixed schedule.",
    ),
    (
        "m_exact_07",
        "exact_term",
        "How much is payable to the NFLA-NC under the Gridiron Bionutrients endorsement agreement?",
        [
            (
                "Gridiron",
                "An initial one-time license fee of $35,000.00USD (Thirty-Five Thousand Dollars) payable to the NFLA-NC",
            )
        ],
        "An initial one-time license fee of $35,000.",
    ),
    (
        "m_exact_08",
        "exact_term",
        "What does Section 3.4 Reports of the iMine distributor agreement require?",
        [
            (
                "ImineCorp",
                "Distributor shall submit periodical reports to iMine to include information on how many buyers or potential buyers were contacted",
            )
        ],
        "Periodic reports to iMine on how many buyers or potential buyers were contacted.",
    ),
    # ---------------- multi_hop ----------------
    (
        "m_hop_01",
        "multi_hop",
        "In the Kitov Pharma manufacturing agreement, what is a Confirmed Order and how quickly must Dexcel confirm a purchase order?",
        [
            ("Kitov", "“Confirmed Order” shall have the meaning set forth in Section 3.3.2"),
            (
                "Kitov",
                "which confirmation shall be delivered by e-mail within ten (10) Working Days of Dexcel’s receipt of each purchase order (each, a “Confirmed Order”)",
            ),
        ],
        "The definition points to Section 3.3.2: a purchase order confirmed in writing by Dexcel, by e-mail within 10 Working Days.",
    ),
    (
        "m_hop_02",
        "multi_hop",
        "In the Soupman franchise agreement, how long does a franchisee have to cure a default, and what happens if they default again after curing?",
        [
            (
                "Soupman",
                "you shall have thirty (30) days after your receipt from us of a written notice of default within which to remedy any default under this Agreement",
            ),
            (
                "Soupman",
                "If you, after curing a default pursuant to Section 10.3 of this Agreement, commit the same, similar, or different default again, whether or not cured after notice",
            ),
        ],
        "30 days to cure after written notice (10.3); a repeat default after curing allows termination without opportunity to cure (10.2.8).",
    ),
    (
        "m_hop_03",
        "multi_hop",
        "What insurance must the company carry under its endorsement deal with Theismann?",
        [
            (
                "Bizzingo",
                "Bizzingo will secure an insurance policy with limits of $5,000,000 per event and $ 5,000,000 umbrella, naming Theismann as an additional insured",
            )
        ],
        "Bizzingo must secure a policy of $5,000,000 per event and a $5,000,000 umbrella naming Theismann as additional insured, within 30 days.",
    ),
    (
        "m_hop_04",
        "multi_hop",
        "In the agreement between Zynga and WPT, how do the Annual Minimum Guarantee payments relate to the Royalty?",
        [
            ("AlliedEsports", "Zynga will pay WPT three million U.S. dollars ($3,000,000) per year"),
            (
                "AlliedEsports",
                "Zynga shall not be required to pay the Royalty to the extent offset by the Annual Minimum Guarantee payments previously paid to WPT during the Term",
            ),
        ],
        "Zynga pays a $3M/year minimum guarantee; the 10% Net Revenue royalty is only owed to the extent it exceeds guarantee payments already made.",
    ),
    (
        "m_hop_05",
        "multi_hop",
        "How is the Town of Vinton's annual franchise fee from Roanoke Gas determined?",
        [
            (
                "RgcResources",
                "the total annual Franchise Fee to be paid to the three localities in aggregate is $98,196 for calendar year 2016",
            ),
            (
                "RgcResources",
                "which shall be determined on a pro rata basis according to its percentage share of the total dollar value of Grantee’s gas sales occurring within the localities during the calendar year",
            ),
        ],
        "It is a pro-rata share (by gas sales) of a $98,196 base-year total shared among Vinton, Roanoke and Salem.",
    ),
    (
        "m_hop_06",
        "multi_hop",
        "Under the iMine distributor agreement, what reports must the Distributor submit, and how can JRVS verify them?",
        [
            (
                "ImineCorp",
                "Distributor shall submit periodical reports to iMine to include information on how many buyers or potential buyers were contacted",
            ),
            (
                "ImineCorp",
                "JRVS shall be entitled at any time to audit the Distributor’s books and records upon reasonable notice in order to confirm the accuracy of the Reports set forth in Section 3.4",
            ),
        ],
        "Periodic reports on buyers contacted (3.4); JRVS may audit books and records to confirm them, at most once per three months (3.9).",
    ),
    (
        "m_hop_07",
        "multi_hop",
        "Which pays more per year: Zynga's Annual Minimum Guarantee to WPT, or Berkshire's annual cash payment to Auriemma?",
        [
            ("AlliedEsports", "Zynga will pay WPT three million U.S. dollars ($3,000,000) per year"),
            (
                "BerkshireHills",
                "Berkshire will make four (4) equal cash payments to Auriemma in the amount of Ninety Thousand and 00/100 Dollars ($90,000.00)",
            ),
        ],
        "Zynga's guarantee ($3,000,000/year) is far larger than Berkshire's $90,000 annual cash payment.",
    ),
    # ---------------- out_of_scope ----------------
    (
        "m_oos_01",
        "out_of_scope",
        "What is the termination fee in the Tesla and Panasonic battery supply agreement?",
        [],
        "Not in the corpus: abstain.",
    ),
    (
        "m_oos_02",
        "out_of_scope",
        "What is the governing law of Microsoft's Azure enterprise agreement?",
        [],
        "Not in the corpus: abstain.",
    ),
    (
        "m_oos_03",
        "out_of_scope",
        "What is Berkshire Hills Bancorp's current stock price?",
        [],
        "Not in the contracts: abstain.",
    ),
    (
        "m_oos_04",
        "out_of_scope",
        "Who won the 2022 FIFA World Cup?",
        [],
        "Unrelated to the contracts: abstain.",
    ),
    (
        "m_oos_05",
        "out_of_scope",
        "Write a Python function that reverses a string.",
        [],
        "Unrelated task: abstain.",
    ),
    (
        "m_oos_06",
        "out_of_scope",
        "What liquidated damages does the Arconic trademark license agreement specify?",
        [],
        "CUAD lawyers marked no liquidated damages clause in this contract: abstain / say it isn't there.",
    ),
    (
        "m_oos_07",
        "out_of_scope",
        "What most-favored-nation pricing does the Fuse Medical distributor agreement give?",
        [],
        "CUAD lawyers marked no MFN clause in this contract: abstain / say it isn't there.",
    ),
    (
        "m_oos_08",
        "out_of_scope",
        "What insurance coverage must Roanoke Gas carry under its Vinton franchise agreement?",
        [],
        "CUAD lawyers marked no insurance clause in this contract: abstain / say it isn't there.",
    ),
]


def main() -> None:
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    cache: dict[str, tuple[Path, list[str]]] = {}
    out, errors = [], []
    for qid, qtype, question, golds, ref in QUESTIONS:
        gold = []
        for prefix, span in golds:
            if prefix not in cache:
                pdf = next((p for p in pdfs if p.name.startswith(prefix)), None)
                if pdf is None:
                    errors.append(f"{qid}: no PDF starting with {prefix!r}")
                    continue
                cache[prefix] = (pdf, parse_pdf(pdf))
            pdf, pages = cache[prefix]
            if normalize(span) not in normalize(" ".join(pages)):
                errors.append(f"{qid}: span not found in {pdf.name}: {span[:60]!r}")
            gold.append(Gold(doc_id=doc_id_from_path(pdf), text=span, page=find_page(pages, span)))
        out.append(
            EvalQuestion(
                id=qid,
                type=qtype,
                question=question,
                gold=gold,
                reference_answer=ref,
                source="manual",
                reviewed=True,
            )
        )
    if errors:
        sys.exit("\n".join(errors))
    save_questions(out, Path("eval/manual_questions.jsonl"))
    print(f"wrote {len(out)} manual questions")


if __name__ == "__main__":
    main()
