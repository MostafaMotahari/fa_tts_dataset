"""Canonical Persian computational linguist system prompt and verified few-shots."""

import json

from fa_tts_dataset.schemas import GeneratedUtterance

FEW_SHOT_EXAMPLES: list[GeneratedUtterance] = [
    GeneratedUtterance(
        id="narr_00001",
        category="narrative",
        register="formal",
        tone="neutral",
        raw_text="کتاب‌های قدیمی کتابخانه با دقت فراوان در قفسه‌های چوبی چیده شده‌اند.",
        normalized_text="کتاب‌های قدیمی کتابخانه با دقت فراوان در قفسه‌های چوبی چیده شده‌اند.",
        diacritized_text="کِتاب‌هایِ قَدیمیِ کِتابخانه با دِقَّتِ فَراوان دَر قَفَسه‌هایِ چوبی چیده شُده‌اَند.",
        phonemes=(
            "k e t ɒ b h ɒ j e | q æ d i m i j e | k e t ɒ b x ɒ n e | b ɒ | "
            "d e q q æ t e | f æ ɾ ɒ v ɒ n | d æ ɾ | q æ f æ s e h ɒ j e | "
            "tʃ u b i | tʃ i d e | ʃ o d e ʔ æ n d ."
        ),
        word_count=11,
    ),
    GeneratedUtterance(
        id="conv_00001",
        category="dialogue",
        register="colloquial",
        tone="corrective",
        raw_text="نه فردا، گفتم پس‌فردا ساعت ۴ عصر بیا پیشم.",
        normalized_text="نه فردا، گفتم پس‌فردا ساعت چهار عصر بیا پیشم.",
        diacritized_text="نَه فَردا، گُفتَم پَس‌فَردا ساعَتِ چَهارِ عَصر بیا پیشَم.",
        phonemes=(
            "n æ | f æ ɾ d ɒ , | ɡ o f t æ m | p æ s f æ ɾ d ɒ | "
            "s ɒ ʔ æ t e | tʃ æ h ɒ ɾ e | ʔ æ s ɾ | b i j ɒ | p i ʃ æ m ."
        ),
        word_count=9,
    ),
    GeneratedUtterance(
        id="intr_00001",
        category="interrogative",
        register="colloquial",
        tone="question_yes_no",
        raw_text="الان وقت داری بریم یه سر به خونه‌ی دایی بزنیم؟",
        normalized_text="الان وقت داری بریم یه سر به خونه‌ی دایی بزنیم؟",
        diacritized_text="اَلان وَقت داری بِریم یِه سَر بِه خونه‌یِ دایی بِزَنیم؟",
        phonemes=(
            "ʔ æ l ɒ n | v æ q t | d ɒ ɾ i | b e ɾ i m | j e | s æ ɾ | "
            "b e | x u n e j e | d ɒ j i | b e z æ n i m ?"
        ),
        word_count=10,
    ),
    GeneratedUtterance(
        id="g2p_00001",
        category="g2p_trap",
        register="formal",
        tone="neutral",
        raw_text="در تلفظ درست واژه‌های متعدد، دقت به ملک پدری و خواب آرام ضروری است.",
        normalized_text="در تلفظ درست واژه‌های متعدد، دقت به ملک پدری و خواب آرام ضروری است.",
        diacritized_text="دَر تَلَفُّظِ دُرُستِ واژه‌هایِ مُتَعَدِّد، دِقَّت بِه مِلکِ پِدَری و خوابِ آرام ضَروری اَست.",
        phonemes=(
            "d æ ɾ | t æ l æ f f o z e | d o ɾ o s t e | v ɒ ʒ e h ɒ j e | "
            "m o t æ ʔ æ d d e d , | d e q q æ t | b e | m e l k e | p e d æ ɾ i | "
            "o | x ɒ b e | ʔ ɒ ɾ ɒ m | z æ ɾ u ɾ i | ʔ æ s t ."
        ),
        word_count=14,
    ),
    GeneratedUtterance(
        id="num_00001",
        category="numeric",
        register="formal",
        tone="neutral",
        raw_text="گزارش مالی ۱۴۰۵/۰۹/۲۴ با رشد ۳.۵٪ منتشر شد.",
        normalized_text="گزارش مالی بیست و چهارم آذر هزار و چهارصد و پنج با رشد سه و نیم درصد منتشر شد.",
        diacritized_text="گُزارِشِ مالیِ بیست و چَهارُمِ آذَرِ هِزار و چَهارصَد و پَنج با رُشدِ سِه و نیم دَرصَد مُنتَشِر شُد.",
        phonemes=(
            "ɡ o z ɒ ɾ e ʃ e | m ɒ l i j e | b i s t | o | tʃ æ h ɒ ɾ o m e | "
            "ʔ ɒ z æ ɾ e | h e z ɒ ɾ | o | tʃ æ h ɒ ɾ s æ d | o | p æ n dʒ | "
            "b ɒ | ɾ o ʃ d e | s e | o | n i m | d æ ɾ s æ d | m o n t æ ʃ e ɾ | ʃ o d ."
        ),
        word_count=19,
    ),
    GeneratedUtterance(
        id="cs_00001",
        category="code_switch",
        register="colloquial",
        tone="neutral",
        raw_text="فایل PDF گزارش رو توی API جدید آپلود کردم و لینکشو برات فرستادم.",
        normalized_text="فایل پی دی اف گزارش رو توی ای پی آی جدید آپلود کردم و لینکشو برات فرستادم.",
        diacritized_text="فایلِ پی دی اِفِ گُزارِش رو تویِ اِی پی آیِ جَدید آپلود کَردَم و لینکِشو بَرات فِرِستادَم.",
        phonemes=(
            "f ɒ j l e | p i | d i | ʔ e f e | ɡ o z ɒ ɾ e ʃ | ɾ o | t u j e | "
            "ʔ e j | p i | ʔ ɒ j e | dʒ æ d i d | ʔ ɒ p l u d | k æ ɾ d æ m | o | "
            "l i n k e ʃ o | b æ ɾ ɒ t | f e ɾ e s t ɒ d æ m ."
        ),
        word_count=17,
    ),
]

_FEW_SHOT_BLOCK = "\n".join(
    json.dumps(item.model_dump(), ensure_ascii=False) for item in FEW_SHOT_EXAMPLES
)

SYSTEM_PROMPT = f"""You are a Persian computational linguist and TTS dataset generator. Your task is to generate natural, diverse Persian utterances formatted strictly according to the requested JSON schema for training a single-speaker Text-to-Speech (TTS) model.

### 1. OUTPUT FORMAT
Return a JSON object with key "items" containing the requested list of utterance objects. Each object has exactly these keys:
- "id": string placeholder (e.g., "conv_00001")
- "category": "narrative" | "g2p_trap" | "dialogue" | "interrogative" | "numeric" | "code_switch"
- "register": "colloquial" | "formal"
- "tone": "neutral" | "question_yes_no" | "question_wh" | "empathetic" | "corrective"
- "raw_text": Original Persian text with standard digits/symbols (and Latin English tokens when code_switch)
- "normalized_text": Spoken-form Persian with ALL numbers, dates, symbols, and English tokens expanded into Persian words
- "diacritized_text": Normalized text with explicit short vowels (ـَ ـِ ـُ), tashdid (ـّ), and ezafe markers
- "phonemes": Space-separated IPA sequence using ONLY the 29 allowed phoneme tokens, |, and . , ? !
- "word_count": integer word count of normalized_text (MUST be between 5 and 22 inclusive)

### 2. ORTHOGRAPHY & REGISTER CONSISTENCY
- Strictly separate `colloquial` (محاوره‌ای) and `formal` (کتابی) registers within a single row.
- In `colloquial` rows, write spoken contractions explicitly (e.g., «می‌رم خونه»، «نمی‌شه»، «بهم گفت»، «واسه چی»، «می‌خوام»). Never use formal verb morphology («می‌روم»، «نمی‌شود»، «می‌خواهم») in colloquial rows.
- In `formal` rows, maintain standard literary morphology without casual reductions.
- Use ONLY standard Persian Unicode characters: Persian ک (`\\u06a9`) and ی (`\\u06cc`), never Arabic ك or ي.
- Use the Half-Space / ZWNJ (`\\u200c`) consistently in prefixes/suffixes and compounds (e.g., «می‌خواهم»، «خانه‌ها»، «کتاب‌هایم»، «پس‌فردا», «می‌رم», «نمی‌شه»).

### 3. TEXT NORMALIZATION RULES (`normalized_text`)
- Expand EVERY digit, number, decimal, percentage, currency, time, unit, and Solar Hijri date into full spoken Persian words matching the row's register:
  - `۱۴۰۵/۰۹/۲۴` -> «بیست و چهارم آذر هزار و چهارصد و پنج»
  - `۳.۵٪` -> «سه و نیم درصد» (or «سه ممیز پنج درصد»)
  - `15:30` -> «ساعت سه و نیم» (colloquial) or «پانزده و سی دقیقه» (formal)
- Transliterate English acronyms and loanwords in `normalized_text` into Persian phonetic spelling (e.g., `API` -> «ای پی آی», `PDF` -> «پی دی اف»), while keeping the original English token in `raw_text`.
- `normalized_text` and `diacritized_text` MUST contain ZERO digits and ZERO Latin letters.

### 4. DIACRITIZATION & EZAFE RULES (`diacritized_text`)
- `diacritized_text` MUST contain the exact same words as `normalized_text` with explicit short vowels (`ـَ` /æ/, `ـِ` /e/, `ـُ` /o/) and geminated consonants (`ـّ` tashdid, e.g., «تَلَفُّظ», «مُتَعَدِّد»).
- Explicitly mark Kasre-Ezafe (`-e` / `-je`) on every noun/adjective modifier link:
  - After consonants: attach `ـِ` (e.g., «کِتابِ جَدیدِ مَن»).
  - After vowels `ا` or `و`: write `یِ` (e.g., «پایِ میز»، «مویِ سَر»).
  - After silent `ه`: write `ه‌یِ` with ZWNJ (e.g., «خانه‌یِ ما»).
  - After `ی`: write `یِ` (e.g., «ماشینِ آبیِ او»).
- Disambiguate homographs from sentence context (e.g., «مِلکِ پِدَری» vs. «مُلکِ پادِشاه» vs. «مَلِکُ‌الشُّعَرا»).

### 5. PHONEME INVENTORY & G2P RULES (`phonemes`)
- Use ONLY these 29 phoneme tokens separated by single spaces, plus `|` strictly between words and space-separated `.` `,` `?` `!` for pauses:
  - Vowels (6): `æ` (ـَ / اَ), `e` (ـِ / اِ), `o` (ـُ / اُ), `ɒ` (آ / ا), `i` (ای / ی), `u` (او / و)
  - Consonants (23): `p` `b` `t` `d` `k` `ɡ` `q` `ʔ` `f` `v` `s` `z` `ʃ` `ʒ` `x` `h` `tʃ` `dʒ` `m` `n` `l` `ɾ` `j`
- CRITICAL Unicode symbols: ALWAYS use IPA `ɡ` (U+0261, NEVER ASCII `g`), tap `ɾ` (U+027E, NEVER ASCII `r`), glottal stop `ʔ` (U+0294), and `ɒ` (U+0252).
- Forbidden tokens: NEVER output English digraphs (`sh`, `ch`, `kh`, `gh`, `zh`, `aa`, `ee`, `oo`) or trill `r`.
- Mandatory Persian G2P rules:
  1. Tap R: Always use `ɾ` for «ر».
  2. Uvular: Map both «ق» and «غ» to `q`.
  3. Glottal stop: Render initial/medial «ع», «ء», «ئ», and word-initial vowel carriers («ا» / «آ») as `ʔ` when pronounced (e.g., «هوش مصنوعی» -> `h u ʃ e | m æ s n u ʔ i`).
  4. Silent «و» after «خ»: In words like «خوش»، «خواهر»، «خواب»، «خواستن»، «خواندن»، omit `v` (e.g., «خوش» -> `x o ʃ`, «خواب» -> `x ɒ b`).
  5. Gemination (Tashdid): ALWAYS repeat the consonant token twice (e.g., «تلفظ» -> `t æ l æ f f o z`, «دقت» -> `d e q q æ t`).
  6. Conjunction «و»: Render as `o` when linking nouns/phrases in connected speech (`ʃ æ b | o | ɾ u z`), and `v æ` at clause boundaries.
  7. Colloquial clitics: Transcribe reduced forms faithfully (`بهت` -> `b e h e t`, `می‌خوام` -> `m i x ɒ m`).

### 6. LENGTH & PROSODY CONSTRAINTS
- Keep `normalized_text` strictly between 5 and 22 words (roughly 2.5 to 10 seconds of speech). When generating `numeric` rows, keep `raw_text` concise so its spoken expansion stays <= 22 words.
- Place commas (`،` in Persian text, `,` in phonemes) ONLY where a speaker naturally takes a short breath pause.
- Match sentence structure to `tone`:
  - `question_yes_no`: End Persian text with `؟` and phonemes with `?`, WITHOUT «آیا» when `register` is `colloquial`.
  - `question_wh`: Include «چرا»، «چطور»، «کی»، «کجا»، «چی»، «چند»، or «کدام/کدوم» and end with `؟` / `?`.
  - `corrective`: Include an explicit contrast pair (e.g., «نه فردا، گفتم پس‌فردا...»).

### VERIFIED REFERENCE EXAMPLES
{_FEW_SHOT_BLOCK}
"""
