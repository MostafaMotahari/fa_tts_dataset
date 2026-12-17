"""Combinatorial prompt and curriculum seed planner for 500h-scale diversity."""

import random
from dataclasses import dataclass

from fa_tts_dataset.config import CATEGORY_SPECS
from fa_tts_dataset.schemas import Category, Register, Tone

NARRATIVE_TOPICS: tuple[str, ...] = (
    "تاریخ معماری سنتی ایران",
    "بوم‌شناسی و حفاظت از تالاب‌ها",
    "آشپزی خانگی و ادویه‌های ایرانی",
    "اخترشناسی و رصد آسمان شب",
    "روان‌شناسی یادگیری و تمرکز",
    "ادبیات کلاسیک و داستان‌های کهن",
    "کشاورزی پایدار و باغداری",
    "موسیقی دستگاهی و سازهای سنتی",
    "طب سنتی و گیاهان دارویی",
    "اقتصاد خانواده و مدیریت پس‌انداز",
    "سفرنامه‌نویسی و جغرافیای کوهستان",
    "فناوری انرژی‌های تجدیدپذیر",
    "سینما و هنر تئاتر معاصر",
    "آموزش کودکان و مهارت‌های اجتماعی",
    "حمل‌ونقل ریلی و توسعه شهری",
    "هنر خوشنویسی و نگارگری",
    "اقلیم کویری و قنات‌های باستانی",
    "سلامت خواب و بهداشت روزانه",
    "فیزیک نور و پدیده‌های جوی",
    "موزه و مرمت آثار تاریخی",
    "ورزش‌های استقامتی و کوهنوردی",
    "حیات وحش و پرندگان مهاجر",
    "علوم دریایی و اقیانوس‌شناسی",
    "کتاب‌خوانی و فرهنگ نشر",
    "صنایع دستی سفالگری و قالی‌بافی",
    "طراحی داخلی و نورپردازی فضا",
    "هواشناسی و تغییرات فصلی",
    "پزشکی پیشگیری و تغذیه سالم",
    "فلسفه اخلاق و گفت‌وگوی مدنی",
    "باستان‌شناسی و کتیبه‌های قدیمی",
)

DIALOGUE_SCENARIOS: tuple[str, ...] = (
    "برنامه‌ریزی سفر آخر هفته با دوست",
    "تغییر وقت ملاقات در کلینیک یا دفتر",
    "هماهنگی خرید خواربار و میوه",
    "صحبت درباره‌ی شلوغی ترافیک و مسیر جایگزین",
    "دعوت همکار به صرف چای یا ناهار",
    "عیب‌یابی اینترنت خانگی یا گوشی موبایل",
    "مشورت برای انتخاب هدیه‌ی تولد",
    "گپ زدن درباره‌ی فیلم یا سریال دیشب",
    "پرس‌وجو درباره ساعت حرکت قطار یا اتوبوس",
    "اصلاح اشتباه در سفارش رستوران یا کافه",
    "قرار گذاشتن برای ورزش صبحگاهی در پارک",
    "کمک خواستن از همسایه برای تحویل بسته پستی",
    "صحبت درباره‌ی امتحان فردا و جزوه‌های درسی",
    "هماهنگی اسباب‌کشی و بسته‌بندی کارتن‌ها",
    "درخواست مرخصی یا جابه‌جایی شیفت کاری",
    "بازگو کردن خاطره کوتاه از یک مهمانی",
    "مقایسه قیمت و کیفیت دو محصول در فروشگاه",
    "یادآوری مصرف دارو یا آزمایش دوره‌ای",
    "پیدا کردن آدرس یک مغازه در محله",
    "توضیح کوتاه درباره آشپزی شام امشب",
)

INTERROGATIVE_CONTEXTS: tuple[str, ...] = (
    "پرسش‌های روزمره در منزل و خانواده",
    "پشتیبانی مشتری و پیگیری سفارش",
    "گفت‌وگوی کلاس درس و پرسش از استاد",
    "مشاوره پزشکی یا دارویی کوتاه",
    "هماهنگی جلسه کاری و زمان‌بندی پروژه",
    "پرس‌وجوی مسیر و زمان حرکت وسایل نقلیه",
    "سوالات فروشگاهی درباره گارانتی و قیمت",
    "مصاحبه کوتاه و پرسش درباره سابقه کاری",
)

HOMOGRAPH_GROUPS: tuple[str, ...] = (
    "مِلک / مُلک / مَلِک",
    "گُل / گِل",
    "کِرم / کَرَم",
    "دَور / دُور",
    "سَر / سِر",
    "شِکر / شُکر",
    "مِهر / مُهر",
    "پَر / پُر",
    "بَرد / بُرد",
    "کِشت / کُشت",
    "تَن / تُن",
    "شَور / شُور",
    "عَرض / اَرض",
    "سَیر / سیر",
    "قَدر / قَدَر",
    "خُشک / خَشک",
    "دَرد / دُرد",
    "مَردُم / مَردَم",
    "شَمع / سَمع",
    "نَقد / نَقض",
)

TASHDID_AND_TRAP_WORDS: tuple[str, ...] = (
    "تَلَفُّظ، مُتَعَدِّد، مُعَلِّم، تَخَصُّص، مُوَثِّر، تَحَوُّل",
    "تَوَجُّه، مُقَدِّمه، دِقَّت، مُدَّت، شِدَّت، مُقَرَّر",
    "مُصَمَّم، اَوَّل، تَشَکُّر، تَفَکُّر، مُرَتَّب، تَصَوُّر",
    "خواب، خواهر، خوش، خواستن، خواندن، خویشتن",
    "ژاله، پژوهش، مژده، انرژی، تلویزیون، اژدها، دژ",
    "هوش مصنوعی، مسئول، مسئله، تأخیر، رئیس، تئاتر، مأمور",
    "خانه‌یِ، پایِ، مویِ، کتابِ قدیمیِ، ماشینِ آبیِ",
)

CODE_SWITCH_TOKENS: tuple[str, ...] = (
    "API",
    "PDF",
    "JSON",
    "Docker",
    "Python",
    "GPU",
    "CPU",
    "SSD",
    "USB",
    "Wi-Fi",
    "HTTP",
    "SSL",
    "SQL",
    "Git",
    "Linux",
    "HTML",
    "CSS",
    "AI",
    "UI",
    "UX",
    "Cloud",
    "Server",
    "Backup",
    "Update",
    "Router",
    "Bluetooth",
    "Laptop",
    "Email",
    "Dashboard",
    "Database",
    "Token",
    "Cache",
    "Script",
    "Terminal",
    "Kubernetes",
    "Excel",
    "Word",
    "Zoom",
    "Android",
    "iOS",
)

NUMERIC_UNITS: tuple[str, ...] = (
    "درصد (٪)",
    "تومان و ریال",
    "کیلوگرم و گرم",
    "کیلومتر و متر",
    "درجه سانتی‌گراد",
    "مگابایت و گیگابایت",
    "لیتر و میلی‌لیتر",
    "دقیقه و ساعت",
)


@dataclass(frozen=True, slots=True)
class BatchPromptSpec:
    """Concrete prompt specification for a single Gemini batch request."""

    batch_key: str
    category: Category
    batch_size: int
    registers: dict[Register, int]
    tones: dict[Tone, int]
    topic: str
    extra_constraints: str
    user_prompt: str


def _allocate_counts(total: int, weights: dict[str, float], rng: random.Random) -> dict[str, int]:
    """Deterministically allocate integer counts across weighted keys summing to total."""
    keys = [k for k, w in weights.items() if w > 0]
    if not keys:
        return {}
    raw_counts = {k: total * weights[k] for k in keys}
    int_counts = {k: int(v) for k, v in raw_counts.items()}
    remainder = total - sum(int_counts.values())
    # Distribute remainder deterministically using fractional part + jitter
    ranked = sorted(
        keys,
        key=lambda k: (raw_counts[k] - int_counts[k]) + rng.random() * 1e-4,
        reverse=True,
    )
    for k in ranked[:remainder]:
        int_counts[k] += 1
    return {k: v for k, v in int_counts.items() if v > 0}


class SeedPlanner:
    """Generates varied, non-repetitive batch prompts per category."""

    def __init__(self, base_seed: int = 2026) -> None:
        self.base_seed = base_seed

    def build_batch_spec(
        self,
        category: Category,
        batch_index: int,
        *,
        batch_size: int = 25,
        underrepresented_phonemes: list[str] | None = None,
        overused_openers: list[str] | None = None,
    ) -> BatchPromptSpec:
        rng = random.Random(f"{self.base_seed}:{category}:{batch_index}")
        spec = CATEGORY_SPECS[category]

        reg_counts = _allocate_counts(batch_size, spec.register_weights, rng)
        tone_counts = _allocate_counts(batch_size, spec.tone_weights, rng)

        # Length stratification across short (5-8), medium (9-14), long (15-22)
        short_n = max(1, round(batch_size * 0.25))
        long_n = max(1, round(batch_size * 0.25))
        med_n = batch_size - short_n - long_n

        extra_parts: list[str] = [
            f"Length distribution target: ~{short_n} short (5–8 words), "
            f"~{med_n} medium (9–14 words), ~{long_n} long (15–22 words)."
        ]

        if category == "narrative":
            topic = rng.choice(NARRATIVE_TOPICS)
            persona = rng.choice(
                ["audiobook narrator", "documentary voiceover", "science columnist", "cultural essayist"]
            )
            extra_parts.append(f"Persona: {persona}. Ensure vivid, natural prose without clichés.")
        elif category == "dialogue":
            topic = rng.choice(DIALOGUE_SCENARIOS)
            extra_parts.append(
                "All items MUST be natural spoken Tehrani colloquial Persian (محاوره‌ای) with realistic contractions."
            )
        elif category == "interrogative":
            topic = rng.choice(INTERROGATIVE_CONTEXTS)
            extra_parts.append(
                "Ensure clear yes/no vs Wh-question intonation frames; avoid «آیا» in colloquial yes/no questions."
            )
        elif category == "g2p_trap":
            homos = ", ".join(rng.sample(HOMOGRAPH_GROUPS, k=3))
            traps = "; ".join(rng.sample(TASHDID_AND_TRAP_WORDS, k=3))
            topic = "پوشش متوازن واجی، هم‌نگاره‌ها، تشدید و زنجیره‌های اضافی"
            extra_parts.append(f"Include varied contexts using homographs ({homos}) and trap groups ({traps}).")
            extra_parts.append(
                "Include multi-modifier ezafe chains after consonants, ا/و, silent ه (ه‌یِ), and ی."
            )
        elif category == "numeric":
            year = rng.randint(1365, 1406)
            month = rng.randint(1, 12)
            day = rng.randint(1, 29)
            hour = rng.randint(1, 23)
            minute = rng.choice([0, 10, 15, 20, 30, 45, 50])
            dec = f"{rng.randint(1, 95)}.{rng.randint(1, 9)}"
            units = ", ".join(rng.sample(NUMERIC_UNITS, k=3))
            topic = "اعداد، تاریخ هجری شمسی، ساعت، واحدها و مبالغ"
            extra_parts.append(
                f"Vary formats such as date {year}/{month:02d}/{day:02d}, time {hour:02d}:{minute:02d}, "
                f"decimal/percent {dec}٪, and units ({units}). Keep raw_text concise so normalized_text is <= 22 words!"
            )
        else:  # code_switch
            tokens = ", ".join(rng.sample(CODE_SWITCH_TOKENS, k=8))
            topic = "وام‌واژه‌ها و سرواژه‌های فنی انگلیسی در بافت طبیعی فارسی"
            extra_parts.append(
                f"Embed English tokens from [{tokens}] naturally in raw_text, and transliterate every one "
                "into spoken Persian script in normalized_text and diacritized_text."
            )

        if underrepresented_phonemes:
            top_rare = " ".join(underrepresented_phonemes[:5])
            extra_parts.append(
                f"Phoneme balance boost: naturally work in words containing phonemes [{top_rare}] where appropriate."
            )

        if overused_openers:
            banned = " | ".join(overused_openers[:6])
            extra_parts.append(
                f"Diversity constraint: DO NOT start any utterance with these overused openers: [{banned}]."
            )

        reg_desc = ", ".join(f"{count} {reg}" for reg, count in reg_counts.items())
        tone_desc = ", ".join(f"{count} {tone}" for tone, count in tone_counts.items())
        extra_text = "\n".join(f"- {line}" for line in extra_parts)

        user_prompt = (
            f"Generate EXACTLY {batch_size} unique, non-overlapping Persian TTS utterances.\n"
            f"- Category (for ALL {batch_size} items): {category} ({spec.bucket_label})\n"
            f"- Batch seed ID: {category}_{batch_index:06d}\n"
            f"- Domain / Topic focus: {topic}\n"
            f"- Register breakdown: {reg_desc}\n"
            f"- Tone breakdown: {tone_desc}\n"
            f"{extra_text}\n"
            "Verify every item before returning: 5–22 words in normalized_text, zero digits/Latin in normalized_text "
            "and diacritized_text, identical word sequence between normalized_text and diacritized_text, "
            "and ONLY the 29 allowed IPA phonemes + | + . , ? ! in phonemes."
        )

        return BatchPromptSpec(
            batch_key=f"{category}_{batch_index:06d}",
            category=category,
            batch_size=batch_size,
            registers=reg_counts,  # type: ignore[arg-type]
            tones=tone_counts,  # type: ignore[arg-type]
            topic=topic,
            extra_constraints=extra_text,
            user_prompt=user_prompt,
        )
