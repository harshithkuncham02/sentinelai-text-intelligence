"""
preprocessing.py - Robust text cleaning + rich feature engineering
"""
import re, string
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib, os

STOPWORDS = {
    'i','me','my','myself','we','our','ours','ourselves','you','your','yours',
    'yourself','yourselves','he','him','his','himself','she','her','hers',
    'herself','it','its','itself','they','them','their','theirs','themselves',
    'what','which','who','whom','this','that','these','those','am','is','are',
    'was','were','be','been','being','have','has','had','having','do','does',
    'did','doing','a','an','the','and','but','if','or','because','as','until',
    'while','of','at','by','for','with','about','against','between','into',
    'through','during','before','after','above','below','to','from','up','down',
    'in','out','on','off','over','under','again','further','then','once','here',
    'there','when','where','why','how','all','both','each','few','more','most',
    'other','some','such','no','nor','not','only','own','same','so','than',
    'too','very','s','t','can','will','just','don','should','now','d','ll',
    'm','o','re','ve','y','ain','aren','couldn','didn','doesn','hadn','hasn',
    'haven','isn','ma','mightn','mustn','needn','shan','shouldn','wasn',
    'weren','won','wouldn'
}

# ── Sentiment lexicons ──────────────────────────────────────────────────────
POSITIVE_WORDS = {
    'love','loved','loves','loving','like','liked','likes','enjoy','enjoyed','enjoys',
    'amazing','awesome','excellent','fantastic','wonderful','brilliant','superb',
    'outstanding','exceptional','remarkable','incredible','magnificent','terrific',
    'great','good','nice','best','better','happy','happiness','glad','pleased',
    'delighted','thrilled','excited','perfect','beautiful','gorgeous','stunning',
    'impressed','impressive','recommend','recommended','worth','worthwhile',
    'helpful','useful','quality','efficient','effective','reliable','satisfied',
    'satisfaction','positive','pleasant','pleasure','joy','joyful','thankful',
    'grateful','appreciate','appreciated','win','winner','winning','success',
    'successful','top','fantastic','fabulous','phenomenal','marvelous','splendid',
    'glorious','charming','delightful','enjoyable','fun','entertaining','easy',
    'smooth','fast','quick','responsive','clean','polished','professional',
    'affordable','valuable','innovative','creative','friendly','kind','helpful'
}

NEGATIVE_WORDS = {
    'hate','hated','hates','hating','dislike','disliked','horrible','terrible',
    'awful','dreadful','atrocious','disgusting','appalling','outrageous','pathetic',
    'worst','bad','poor','inferior','disappointing','disappointed','disappointment',
    'frustrating','frustrated','frustration','annoying','annoyed','irritating',
    'irritated','useless','worthless','garbage','trash','junk','crap','broken',
    'defective','faulty','damaged','failure','fail','failed','fails','failing',
    'waste','wasted','regret','regretted','sorry','problem','problems','issue',
    'issues','bug','bugs','error','errors','crash','crashed','slow','laggy',
    'unreliable','unstable','scam','fraud','fake','lie','lied','lying','misleading',
    'deceptive','dishonest','rude','arrogant','incompetent','negligent','careless',
    'overpriced','expensive','cheap','shoddy','flimsy','uncomfortable','ugly',
    'nightmare','disaster','catastrophe','crisis','angry','anger','furious','mad',
    'upset','unhappy','miserable','depressed','sad','hurt','pain','suffering',
    'toxic','harmful','dangerous','unsafe','unacceptable','unacceptable','never',
    'avoid','boycott','refund','return','complaint','complain','complained'
}

# ── Sarcasm lexicons ────────────────────────────────────────────────────────
SARCASM_PHRASES = [
    'oh yeah','oh sure','oh wow','oh great','oh fantastic','oh brilliant',
    'oh absolutely','oh definitely','oh clearly','oh obviously',
    'yeah right','yeah sure','sure thing','totally makes sense',
    'obviously brilliant','clearly genius','absolutely love it',
    'love how','love when','love that','love the way',
    'great job','great work','brilliant idea','genius idea','wonderful idea',
    'thanks for nothing','thanks a lot','much appreciated',
    'not at all','not even close','not a chance',
    'because that makes sense','makes total sense','makes perfect sense',
    'what could possibly go wrong','what could go wrong',
    'who knew','who would have thought','who could have guessed',
    'shocking','so shocking','color me shocked','totally shocked',
    'as if','yeah as if','right as if',
    'sure because','yeah because','obviously because',
    'love it when they','love it how','just love it',
    'so helpful','very helpful','extremely helpful','super helpful',
    'worked perfectly','works great','works perfectly',
    'so surprised','very surprised','not surprised at all',
    'genius move','smart move','brilliant move','bold move',
    'wow thanks','wow great','wow amazing','wow what a',
    'how wonderful','how brilliant','how amazing','how great',
    'just what i needed','exactly what i needed','perfect timing',
    'another great','another brilliant','another wonderful',
    'best thing ever','greatest thing ever',
    'so happy','extremely happy','beyond happy','thrilled to pieces'
]

SARCASM_PATTERNS = [
    r'!\s*$',                          # ends with !
    r'\b[A-Z]{3,}\b',                  # ALL CAPS words
    r'(love|great|amazing|brilliant|fantastic|wonderful|perfect|excellent)\b.{0,30}(not|never|fail|broke|worst|terrible|awful)',
    r'(not|never).{0,20}(love|great|amazing|wonderful|perfect)',
    r'\boh\s+(wow|great|sure|yeah|absolutely|definitely|clearly)\b',
    r'\btotally\s+(normal|fine|okay|acceptable|reasonable|makes sense)\b',
    r'\bclearly\s+(genius|brilliant|smart|helpful|useful)\b',
    r'\bobviously\s+(great|perfect|helpful|brilliant|smart)\b',
    r'(worst|terrible|awful|horrible).{0,30}(ever|always|again|still)',
    r'\bsure(ly)?\s+(because|that|they|it)\b',
    r'\byeah\s+(right|sure|because|that|no)\b',
]

# ── Manipulation lexicons ────────────────────────────────────────────────────
MANIPULATION_PHRASES = [
    # urgency
    'act now','click now','act fast','limited time','limited offer','limited spots',
    'expires tonight','expires soon','before it disappears','before its gone',
    'before midnight','deadline tonight','last chance','dont miss out',
    'dont miss this','missing out','running out','selling fast',
    # conspiracy / distrust
    'wake up','wake up sheeple','sheeple','they dont want you','they are hiding',
    'government hiding','mainstream media','fake news','deep state',
    'big pharma','they wont tell you','what they dont tell','banned truth',
    'censored','being censored','they censored','deleted this','share before deleted',
    'share before ban','share before removed','share before they','before they delete',
    'before they ban','before they remove','watch before removed','read before removed',
    'the truth about','hidden truth','shocking truth','real truth','suppressed truth',
    'what the media','what doctors','what scientists dont','what they hide',
    'they lied','they are lying','the lie about','expose the truth',
    # miracle claims
    'one weird trick','miracle cure','miracle treatment','miracle solution',
    'doctors hate','doctors dont want','scientists hate','they dont want you to know',
    'cure all','cures everything','cures cancer','guaranteed cure',
    'scientifically proven','clinically proven','100 percent effective',
    'results guaranteed','guaranteed results','money back guaranteed',
    'lose weight fast','lose 30 pounds','lose 20 pounds','instant results',
    'overnight results','works in days','works immediately',
    # free money scams
    'free money','claim your money','unclaimed money','free cash','free gift',
    'you have won','you are selected','exclusive access','exclusive offer',
    'secret method','secret formula','secret system','insider secret',
    'make money fast','earn money fast','work from home earn',
    'make thousands','earn thousands','five thousand a day','make five thousand',
    # fear / alarm
    'urgent alert','urgent warning','breaking alert','important alert',
    'your rights','taking away your rights','losing your freedom',
    'they are coming','they will take','government takeover',
    'you are being monitored','being watched','being tracked',
    'your bank','your account has','immediately contact',
    'warning your','danger your','health warning',
]

MANIPULATION_PATTERNS = [
    r'\b(share|forward|repost|retweet)\s+(this|before|now|immediately|quickly)\b',
    r'\b(share|forward)\s+.{0,20}\s+(everyone|everywhere|immediately|now|quickly)\b',
    r'\b(urgent|breaking|alert|warning)\s*[:\-!]',
    r'[A-Z]{4,}',                      # lots of caps = alarm
    r'\b100\s*%\s*(guaranteed|proven|effective|natural|safe)\b',
    r'\b(free|claim|win|won|winner)\s+(now|today|tonight|immediately)\b',
    r'\bthey\s+(deleted|removed|banned|censored|hid|suppressed)\b',
    r'\b(doctors?|scientists?|experts?)\s+(hate|fear|suppress|hide|banned)\b',
    r'\b(government|elite|globalist|deep state)\s+(hiding|hiding|suppressing|controlling)\b',
    r'\bwake\s+up\b',
    r'\bsheep(le)?\b',
]


def clean_text(text):
    if not isinstance(text, str):
        text = str(text) if text is not None else ''
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[@#](\w+)', r' \1 ', text)   # keep hashtag/mention words
    text = text.translate(str.maketrans(string.punctuation, ' '*len(string.punctuation)))
    text = re.sub(r'\d+', ' ', text)
    text = ' '.join(text.split())
    return text


def simple_lemmatize(word):
    rules = [('ies','y'),('ied','y'),('ves','f'),('ing',''),
             ('ness',''),('ment',''),('ful',''),('less',''),
             ('able',''),('ible',''),('ous',''),('ive',''),
             ('est',''),('er',''),('ed',''),('ly',''),('es',''),('s','')]
    if len(word) < 5:
        return word
    for suf, rep in rules:
        if word.endswith(suf) and len(word)-len(suf) >= 3:
            return word[:-len(suf)] + rep
    return word


def lemmatize_text(text):
    tokens = text.split()
    tokens = [simple_lemmatize(t) for t in tokens
              if t not in STOPWORDS and len(t) > 2]
    return ' '.join(tokens)


def preprocess(text):
    return lemmatize_text(clean_text(text))


def lexicon_sentiment_score(text):
    """Return (pos_count, neg_count, net_score) from lexicon."""
    words = clean_text(text).split()
    pos = sum(1 for w in words if w in POSITIVE_WORDS)
    neg = sum(1 for w in words if w in NEGATIVE_WORDS)
    net = pos - neg
    return pos, neg, net


def sarcasm_score_lexicon(text):
    """Score text for sarcasm signals — higher = more sarcastic."""
    tl = text.lower()
    score = 0
    # phrase matches
    for p in SARCASM_PHRASES:
        if p in tl:
            score += 2
    # regex patterns
    for pat in SARCASM_PATTERNS:
        if re.search(pat, text):
            score += 1
    # structural signals
    score += min(text.count('!'), 3)
    score += min(text.count('?'), 2)
    caps_words = len([w for w in text.split() if w.isupper() and len(w) > 2])
    score += min(caps_words, 3)
    score += text.count('...')
    # contrast: positive words followed by negative context
    pos_count, neg_count, _ = lexicon_sentiment_score(text)
    if pos_count > 0 and neg_count > 0:
        score += 2
    return score


def manipulation_score_lexicon(text):
    """Score text for manipulation signals — higher = more manipulative."""
    tl = text.lower()
    score = 0
    for p in MANIPULATION_PHRASES:
        if p in tl:
            score += 2
    for pat in MANIPULATION_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            score += 1
    caps_words = len([w for w in text.split() if w.isupper() and len(w) > 2])
    score += min(caps_words * 2, 6)
    score += min(text.count('!'), 3)
    return score


def extract_features(texts):
    """Rich handcrafted feature vector per text."""
    features = []
    for text in texts:
        original = str(text)
        tl = original.lower()

        excl  = min(original.count('!'), 5)
        quest = min(original.count('?'), 3)
        caps_ratio = sum(1 for c in original if c.isupper()) / max(len(original), 1)
        caps_words = len([w for w in original.split() if w.isupper() and len(w) > 2])
        ellipsis   = original.count('...')
        word_count = len(tl.split())
        avg_word_len = (sum(len(w) for w in tl.split()) / max(word_count, 1))
        repeated   = len(re.findall(r'(.)\1{2,}', original))

        pos_count, neg_count, net_sent = lexicon_sentiment_score(original)
        sarc_lex  = sarcasm_score_lexicon(original)
        manip_lex = manipulation_score_lexicon(original)

        # Contrast ratio (mix of pos+neg = sarcasm signal)
        total_sentiment = pos_count + neg_count
        contrast = (min(pos_count, neg_count) / max(total_sentiment, 1))

        features.append([
            excl, quest,
            caps_ratio * 10, caps_words,
            ellipsis, repeated,
            word_count / 20, avg_word_len,
            pos_count, neg_count, net_sent,
            sarc_lex,       # KEY sarcasm signal
            manip_lex,      # KEY manipulation signal
            contrast,       # pos+neg mix signal
            int(sarc_lex >= 3),   # binary sarcasm flag
            int(manip_lex >= 3),  # binary manipulation flag
            int(net_sent > 2),    # strong positive
            int(net_sent < -2),   # strong negative
        ])
    return np.array(features, dtype=float)


def build_tfidf_vectorizer(ngram_range=(1, 3), max_features=50000):
    return TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
        min_df=1, max_df=0.95,
        analyzer='word',
        token_pattern=r'\b[a-zA-Z][a-zA-Z]+\b'
    )

# Additional sarcasm phrases appended for better coverage
SARCASM_PHRASES += [
    'totally reasonable','totally normal','totally acceptable','totally fine',
    'totally okay','totally worth it','totally makes sense','totally justified',
    'perfectly reasonable','perfectly normal','perfectly acceptable','perfectly fine',
    'completely normal','completely reasonable','completely acceptable',
    'amazing idea','brilliant idea','great idea','wonderful idea','fantastic idea',
    'what an amazing','what a great','what a brilliant','what a wonderful',
    'sure charging','sure paying','sure spending','sure waiting',
    'charging double','charging extra','charging more for less',
    'removing the only','removing what worked','removed the one',
    'only feature that worked','only thing that worked',
    'wow what a','wow such','wow very','wow so',
    'such a great','such a brilliant','such an amazing',
    'totally get it','completely get it','absolutely get it',
    'makes so much sense','makes total sense','makes complete sense',
    'so glad they','really glad they','thrilled they','delighted they',
]

# College/WhatsApp group specific sarcasm phrases
SARCASM_PHRASES += [
    'oh wow another assignment', 'another assignment due', 'so much fun',
    'yeah sure because', 'definitely have nothing else to do',
    'another deadline changed', 'last minute really helpful',
    'love surprise tests', 'zero notice fantastic', 'surprise test',
    'changing the syllabus', 'one week before exams makes',
    'oh sure the wifi', 'works perfectly', 'can definitely submit',
    'cancelled class announced', 'minutes before very professional',
    'yeah right attendance', 'marked properly this time',
    'brilliant idea to schedule', 'same day really thoughtful',
    'portal crashes exactly when', 'assignments are due amazing',
    'power cuts during online', 'completely normal right',
    'eight am classes', '8am classes on monday',
    'projector works perfectly', 'exam timetable released one day',
    'internal marks updated after', 'assignment portal goes down',
    'surprise test what a wonderful', 'college wifi is the best',
    'answering ten assignments', 'canteen food is absolutely delicious',
    'yet another surprise', 'what a wonderful way',
    'love how they cancel', 'love how the portal',
    'wow yet another', 'oh great internal marks',
    'sure because 8am', 'how efficient', 'super convenient',
]

# College-specific manipulation phrases  
MANIPULATION_PHRASES += [
    'share before admin deletes', 'free internship certificate',
    'hiding placement data', 'share before removed',
    'exam paper leaked', 'real syllabus share',
    'professors ban', 'secret study method',
    'scholarship will be cancelled', 'exam hall ticket will be cancelled',
    'college id will be deactivated', 'verify immediately',
    'pay now or miss out', 'lose your spot',
    'pay now or regret', 'slots fill up',
    'hiding fee hike', 'hiding the real syllabus',
    'free laptop scheme', 'government removes offer',
    '100 percent job guarantee', 'guaranteed job placement',
    'job placement in 30 days', 'professors hide from',
    'what toppers actually do', 'they are hiding placement',
    'college management hiding', 'admin deletes',
]
