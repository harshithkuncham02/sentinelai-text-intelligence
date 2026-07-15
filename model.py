"""
model.py - Robust SVM training with large diverse dataset + calibrated thresholds
"""
import numpy as np, os, scipy.sparse as sp, warnings, joblib
warnings.filterwarnings('ignore')
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.calibration import CalibratedClassifierCV
from preprocessing import preprocess, extract_features, build_tfidf_vectorizer

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODELS_DIR, exist_ok=True)


def generate_dataset():
    """Large, diverse training dataset covering real-world social media patterns."""

    # ═══════════════ SENTIMENT DATA ════════════════════════════════════════
    positive = [
        # Reviews
        "This product is absolutely incredible! Best purchase I've made all year.",
        "Exceeded all my expectations. The quality is outstanding and delivery was fast.",
        "I love everything about this. Works perfectly and looks beautiful.",
        "Amazing customer service! They resolved my issue within minutes.",
        "Five stars all the way. Highly recommend to everyone.",
        "This is hands down the best product in its category.",
        "Fantastic quality, great price, and super fast shipping. Very satisfied.",
        "The team went above and beyond to make sure I was happy. Impressive!",
        "Brilliant product. Exactly what I needed and it works flawlessly.",
        "So happy with this purchase! It's even better than described.",
        "Perfect condition, fast delivery, and exactly as advertised. Love it!",
        "Outstanding performance. This exceeded my wildest expectations.",
        "Best money I've ever spent. Absolutely worth every penny.",
        "Incredible build quality and superb customer support. 10 out of 10.",
        "Just received my order and I am completely blown away by the quality.",
        "Really impressed with how well this works. Highly recommend.",
        "Great value for money. Much better than competing products.",
        "Wonderful experience from start to finish. Will definitely buy again.",
        "The customer service was amazing and the product is top notch.",
        "Very pleased with this. It's exactly what I was looking for.",
        # Social media positive
        "Had the most amazing day today! Life is truly beautiful.",
        "Just got promoted at work! All the hard work paid off!",
        "This community is so supportive and kind. Grateful for all of you.",
        "Completed my first marathon today! So proud of myself!",
        "Just got engaged to my best friend! The happiest day of my life!",
        "Graduated today after years of hard work. Dreams do come true!",
        "Feeling so grateful for the wonderful people in my life.",
        "Such a perfect weekend with family and friends. Life is good!",
        "Started my new job today and the team is absolutely wonderful.",
        "Finally finished my degree! So excited for what the future holds!",
    ]

    negative = [
        # Reviews
        "This is absolutely terrible. Complete waste of money. Do not buy.",
        "Worst product I have ever purchased. Stopped working after two days.",
        "Horrible quality and even worse customer service. Completely useless.",
        "I hate this product so much. It broke immediately and they refused a refund.",
        "Disgusting experience from start to finish. Zero stars if I could.",
        "Complete garbage. Nothing works as described. Total scam.",
        "Avoid at all costs. This is a waste of money and a disappointment.",
        "Broken on arrival and customer support was rude and unhelpful.",
        "Absolutely dreadful. The worst purchase I have ever made in my life.",
        "Terrible quality, arrived damaged, and they ignored my complaints.",
        "Do not buy this. It is cheap, flimsy, and falls apart immediately.",
        "Awful product backed by nonexistent customer service. Furious.",
        "Completely useless. Does not work at all. Total fraud.",
        "I am beyond frustrated. This product ruined my entire experience.",
        "Worst decision I ever made buying this garbage product.",
        "Nightmarish experience. Defective product and no help from support.",
        "Ridiculously overpriced for such terrible quality. Regret buying.",
        "Crashed on day one and support never responded. Utterly useless.",
        "The build quality is absolutely pathetic. Falls apart immediately.",
        "Extremely disappointed. This is not as described and does not work.",
        # Social media negative
        "So angry right now. This has been the worst day of my entire life.",
        "Utterly devastated. I cannot believe what just happened to me.",
        "Absolutely disgusted by the behavior I witnessed today. Unacceptable.",
        "This is heartbreaking. I trusted them and they completely let me down.",
        "Furious and disappointed. Cannot believe how badly I was treated.",
        "The most frustrating experience imaginable. I am done with all of it.",
        "Depressed and exhausted. When does it ever get better?",
        "This city is a nightmare. Crime, filth, and nobody cares.",
        "Lost my job today. Feeling hopeless and scared about the future.",
        "Absolutely betrayed by someone I trusted completely. So hurt.",
    ]

    neutral = [
        "The product arrived today in good condition as described.",
        "Received my order within the estimated delivery timeframe.",
        "The item matches the description on the website.",
        "It does what it is supposed to do.",
        "Standard quality, nothing exceptional but nothing wrong either.",
        "Average product for the average price. Does the job.",
        "Delivery was on time and the packaging was adequate.",
        "The product is functional and meets basic requirements.",
        "Works as expected, no issues to report.",
        "Acceptable quality for what it is.",
        "Neither impressed nor disappointed. It works fine.",
        "The features are as listed. Nothing surprising.",
        "Typical product in every way. Gets the job done.",
        "Received the package in acceptable condition.",
        "The size and color are exactly as shown in the photos.",
        "Meeting was scheduled for 3pm and ran on time.",
        "The report was submitted before the deadline.",
        "Company announced new office hours starting next month.",
        "The update will be released in the next quarter.",
        "Survey results show mixed opinions across age groups.",
        "New policy takes effect from the first of the month.",
        "The temperature today is around 22 degrees celsius.",
        "The store opens at 9am and closes at 6pm.",
        "The package weighs approximately two kilograms.",
        "The flight departs at 14:30 from terminal B.",
        "The team consists of twelve members from various departments.",
        "The report contains forty pages including the appendix.",
        "Registration closes on Friday at midnight.",
        "The product comes in three colors: red, blue, and black.",
        "Shipping usually takes three to five business days.",
    ]

    # ═══════════════ SARCASM DATA ═══════════════════════════════════════════
    sarcastic = [
        # Classic sarcasm patterns
        "Oh yeah, because waiting 3 hours for customer support is TOTALLY acceptable.",
        "Wow, what a GREAT idea to charge double and deliver half. Really brilliant!",
        "Sure, because products breaking after one day is completely normal behavior.",
        "Oh absolutely, I LOVE paying full price for something that doesn't work.",
        "Yeah right, the customer is always wrong. That makes total sense.",
        "Because that makes perfect sense — raise prices while cutting quality.",
        "Oh totally fine that they shipped the wrong item. Completely acceptable!",
        "Wow thanks for the AMAZING help. Really solved absolutely everything!",
        "Sure, their premium service is worth every penny. If you enjoy wasting money.",
        "Love how they promise 24/7 support and then vanish for three days.",
        "What a genius move — delete all the negative reviews. Brilliant strategy!",
        "Oh definitely, a 5-star product that stops working day 2 makes perfect sense.",
        "Yeah right, 'easy setup' they said. Only took me six hours. So easy!",
        "Clearly designed by someone who has never actually used a computer before.",
        "Oh sure, their warranty means so much. They just find creative excuses.",
        "Shocking that a premium brand delivers such bargain-bin quality. Who knew!",
        "Who knew that 'waterproof' would mean 'breaks if it gets slightly wet'?",
        "Love getting spam after unsubscribing five times. Really great service!",
        "Wow, another update that broke everything. Such an incredible improvement!",
        "Love that they removed the only feature that actually worked. Pure genius.",
        "Oh how wonderful, they increased prices AND made the product smaller.",
        "Sure because losing all my data twice is just part of the normal experience.",
        "Absolutely love their 'premium' support — a canned response after 48 hours.",
        "Great, they made the interface worse AND added more bugs. Amazing work.",
        "Oh wow, so happy my expensive item arrived completely shattered. Fantastic!",
        # More subtle sarcasm
        "Love how they always manage to disappoint in new and creative ways.",
        "Yeah their customer service is just SO helpful. Truly remarkable.",
        "Oh definitely recommend this to anyone who enjoys frustration and regret.",
        "Wow, the quality is just as advertised — if the ad promised garbage.",
        "Such impressive incompetence. You almost have to admire it.",
        "Oh brilliant, another policy change that benefits nobody but themselves.",
        "Because obviously what customers want is FEWER features at HIGHER prices.",
        "Sure I love being charged for a service that stopped working months ago.",
        "Yeah right, this is definitely worth the premium price. Totally.",
        "Oh great, they fixed the bug I never had and broke the one I relied on.",
        "Love how they took a working product and made it completely unusable.",
        "Wow, another email explaining why my refund won't be processed. So helpful.",
        "Sure the 5 day shipping estimate definitely means it will arrive in 5 days.",
        "Oh how lovely, my order shipped to the completely wrong address again.",
        "Clearly their quality control team is doing a fantastic job as always.",
    ]

    not_sarcastic = [
        "This product genuinely exceeded my expectations in every way.",
        "I was very frustrated with the long wait time for customer support.",
        "The price increase is disappointing given the reduced quality.",
        "I had a real problem with the product and they fixed it quickly.",
        "The setup process was straightforward and well-documented.",
        "Their customer service team was very helpful with my issue.",
        "The product quality matches the price point reasonably well.",
        "I appreciate the improvements made in the latest update.",
        "The delivery was delayed but they communicated proactively about it.",
        "Overall a positive experience with only minor issues.",
        "The product broke and I was genuinely very disappointed.",
        "Their warranty support resolved my claim quickly and professionally.",
        "I found the instructions clear and easy to follow step by step.",
        "The customer representative listened and solved my problem quickly.",
        "Very satisfied with the purchase after three months of use.",
        "The product arrived slightly damaged but they sent a replacement.",
        "I genuinely liked the new features added in the recent update.",
        "The price is on the high side but the quality does justify it.",
        "The app now works smoothly and reliably on my device.",
        "Genuinely happy with how the product has performed over time.",
        "I'm actually impressed by how well this works in real conditions.",
        "The packaging was careful and the product arrived in perfect condition.",
        "Honest assessment: the product has both pros and cons.",
        "Customer service was polite and resolved my issue within 24 hours.",
        "I genuinely recommend this product based on my actual experience.",
        "The product does exactly what it claims, which I appreciate.",
        "Actually very pleased with this purchase after initial skepticism.",
        "The delivery was fast and the packaging was very secure.",
        "My complaint was taken seriously and resolved professionally.",
        "I had mixed feelings but overall the experience was positive.",
    ]

    # ═══════════════ MANIPULATION DATA ══════════════════════════════════════
    manipulative = [
        # Conspiracy / fake news
        "WAKE UP SHEEPLE! They don't want you to know this secret cure!",
        "URGENT: Share before this gets deleted! The truth they hide from you!",
        "Big pharma HATES this one weird trick! Doctors are furious! Click now!",
        "The mainstream media won't tell you this SHOCKING truth. Act now!",
        "Deep state conspiracy EXPOSED! Share immediately before it gets banned!",
        "BREAKING: Government hiding this from you! Read before they delete it!",
        "They deleted this video 3 times already! The truth about what's in your food!",
        "Share this before they ban it! What they refuse to tell you about vaccines!",
        "EXPOSED: The global elite plan revealed! Share to save humanity now!",
        "This banned video proves everything they lied about! Watch now!",
        "The vaccination truth they are censoring! Forward to everyone you know!",
        "SHOCKING: What your doctor is paid to hide from you! Must read now!",
        "They censored this post 5 times already. Share before it disappears!",
        "Government hiding this natural cure! They profit from keeping you sick!",
        "Deep state doesn't want you to see this. Share before midnight!",
        # Miracle / health scams
        "Doctors HATE this man for discovering what cures everything naturally!",
        "Miracle weight loss secret Big Pharma buried! Lose 30 pounds in 30 days!",
        "One weird trick eliminates diabetes forever! Doctors are furious!",
        "Scientists discovered a cure they are hiding from you! 100% guaranteed!",
        "This ancient remedy cures everything. Scientifically proven guaranteed!",
        "Lose weight overnight with this banned secret! Results guaranteed!",
        "Miracle cure that reverses aging banned by FDA! Get it before it's gone!",
        "The cancer cure they don't want you to know — cures everything naturally.",
        "Big pharma suppressed this cure for decades! Works 100% guaranteed!",
        "Clinically proven miracle that doctors refuse to prescribe. Claim yours!",
        # Financial scams
        "FREE MONEY available right now! Claim yours before midnight deadline!",
        "Make five thousand dollars a day working from home! Exclusive method!",
        "URGENT: Your bank account is being drained! Click this link immediately!",
        "You have been selected for exclusive financial assistance! Act now!",
        "Exclusive secret investment method revealed! Limited spots act fast!",
        "Claim your unclaimed money now! Thousands waiting for you! Act today!",
        "WARNING: Your account has been compromised! Click here immediately!",
        "Secret forex method earns thousands daily! Spots filling fast claim now!",
        # Fear / urgency tactics  
        "URGENT ALERT: Your rights are being taken away RIGHT NOW. Act immediately!",
        "Share if you're not a sheep! 99% won't because they are brainwashed!",
        "You are being monitored. Use this SECRET app to stay free. Limited time!",
        "FACT: The elite control everything you eat see and read. Wake up now!",
        "They are tracking you right now. This is how to stop them immediately!",
        "Your freedom expires tonight if you don't act! Share this immediately!",
        "LIMITED TIME: The government is watching this page. Download now!",
        "Forward to 10 friends or something terrible will happen to you tonight!",
        "This message will be deleted in 24 hours. Screenshot and share now!",
        "They are shutting this down tonight! Download before midnight!",
    ]

    not_manipulative = [
        "New research suggests that regular exercise improves mental health.",
        "The government announced new infrastructure investment plans today.",
        "Scientists published findings on climate in a peer-reviewed journal.",
        "The company released its quarterly earnings report this morning.",
        "Health officials recommend staying up to date with vaccinations.",
        "Researchers found a correlation between diet and heart health.",
        "The new policy will take effect starting next quarter as planned.",
        "Financial experts suggest diversifying your investment portfolio.",
        "The study followed ten thousand participants over twenty years.",
        "Community volunteers cleaned up the local park this weekend.",
        "The documentary explores multiple perspectives on the topic.",
        "Local officials held a public forum to discuss the proposed changes.",
        "The nonprofit organization raised funds for disaster relief efforts.",
        "Scientists continue to study the long-term effects of the treatment.",
        "The report presents both challenges and opportunities in the sector.",
        "Archaeologists discovered ancient artifacts at the excavation site.",
        "University researchers published their findings in a major journal.",
        "Environmental advocates are pushing for stronger climate legislation.",
        "The product was developed over three years of extensive testing.",
        "Community leaders are collaborating on affordable housing solutions.",
        "The annual health survey tracks population wellness indicators.",
        "Engineers certified the infrastructure meets all safety standards.",
        "The charity distributes aid to displaced families in the region.",
        "Farmers are adopting more sustainable agricultural practices.",
        "The independent review compared multiple methodologies objectively.",
        "New legislation was passed after extensive bipartisan debate.",
        "Public health officials updated their guidance based on new data.",
        "The company announced a merger pending regulatory approval.",
        "Local schools are piloting new STEM curriculum this semester.",
        "Researchers are conducting double-blind trials for the new treatment.",
    ]

    texts = (positive + negative + neutral +
             sarcastic + not_sarcastic +
             manipulative + not_manipulative)

    np_, nn_, nne_ = len(positive), len(negative), len(neutral)
    ns_, nns_ = len(sarcastic), len(not_sarcastic)
    nm_, nnm_ = len(manipulative), len(not_manipulative)

    sentiment_labels = (
        ['positive']*np_ + ['negative']*nn_ + ['neutral']*nne_ +
        ['negative']*15 + ['neutral']*15 + ['positive']*10 +   # sarcastic often negative/neutral
        ['positive']*10 + ['negative']*10 + ['neutral']*10 +   # not-sarcastic mixed
        ['negative']*20 + ['neutral']*20 + ['negative']*(nm_//10) +  # manipulative mostly negative
        ['positive']*10 + ['negative']*10 + ['neutral']*10      # not-manipulative mixed
    )

    sarcasm_labels = (
        [0]*np_ + [0]*nn_ + [0]*nne_ +
        [1]*ns_ + [0]*nns_ +
        [0]*nm_ + [0]*nnm_
    )

    manipulation_labels = (
        [0]*np_ + [0]*nn_ + [0]*nne_ +
        [0]*ns_ + [0]*nns_ +
        [1]*nm_ + [0]*nnm_
    )

    min_len = min(len(texts), len(sentiment_labels), len(sarcasm_labels), len(manipulation_labels))
    return texts[:min_len], sentiment_labels[:min_len], sarcasm_labels[:min_len], manipulation_labels[:min_len]


def compute_metrics(y_true, y_pred, label_type='binary'):
    avg = 'binary' if label_type == 'binary' else 'weighted'
    return {
        'accuracy':  round(accuracy_score(y_true, y_pred)*100, 2),
        'precision': round(precision_score(y_true, y_pred, average=avg, zero_division=0)*100, 2),
        'recall':    round(recall_score(y_true, y_pred, average=avg, zero_division=0)*100, 2),
        'f1':        round(f1_score(y_true, y_pred, average=avg, zero_division=0)*100, 2),
    }


def train_sentiment_model(texts, labels):
    processed = [preprocess(t) for t in texts]
    vec = build_tfidf_vectorizer(ngram_range=(1,2), max_features=40000)
    X = vec.fit_transform(processed)
    feats = extract_features(texts)
    Xc = sp.hstack([X, sp.csr_matrix(feats)])
    le = LabelEncoder()
    y = le.fit_transform(labels)
    cw = compute_class_weight('balanced', classes=np.unique(y), y=y)
    clf = LinearSVC(C=0.5, max_iter=10000, class_weight=dict(zip(np.unique(y), cw)), dual=False)
    clf.fit(Xc, y)
    # Wrap with calibration for probability estimates
    cal = CalibratedClassifierCV(clf, cv=3)
    cal.fit(Xc, y)
    pred = cal.predict(Xc)
    metrics = compute_metrics(y, pred, 'multiclass')
    joblib.dump(cal, os.path.join(MODELS_DIR, 'sentiment_model.pkl'))
    joblib.dump(vec, os.path.join(MODELS_DIR, 'sentiment_vectorizer.pkl'))
    joblib.dump(le,  os.path.join(MODELS_DIR, 'sentiment_encoder.pkl'))
    return metrics


def train_sarcasm_model(texts, labels):
    processed = [preprocess(t) for t in texts]
    vec = build_tfidf_vectorizer(ngram_range=(1,3), max_features=40000)
    X = vec.fit_transform(processed)
    feats = extract_features(texts)
    Xc = sp.hstack([X, sp.csr_matrix(feats)])
    y = np.array(labels)
    cw = compute_class_weight('balanced', classes=np.unique(y), y=y)
    clf = SVC(kernel='rbf', C=5.0, gamma='scale',
              class_weight=dict(zip(np.unique(y), cw)), probability=True)
    clf.fit(Xc, y)
    pred = clf.predict(Xc)
    metrics = compute_metrics(y, pred, 'binary')
    joblib.dump(clf, os.path.join(MODELS_DIR, 'sarcasm_model.pkl'))
    joblib.dump(vec, os.path.join(MODELS_DIR, 'sarcasm_vectorizer.pkl'))
    return metrics


def train_manipulation_model(texts, labels):
    processed = [preprocess(t) for t in texts]
    vec = build_tfidf_vectorizer(ngram_range=(1,3), max_features=40000)
    X = vec.fit_transform(processed)
    feats = extract_features(texts)
    Xc = sp.hstack([X, sp.csr_matrix(feats)])
    y = np.array(labels)
    cw = compute_class_weight('balanced', classes=np.unique(y), y=y)
    clf = SVC(kernel='rbf', C=5.0, gamma='scale',
              class_weight=dict(zip(np.unique(y), cw)), probability=True)
    clf.fit(Xc, y)
    pred = clf.predict(Xc)
    metrics = compute_metrics(y, pred, 'binary')
    joblib.dump(clf, os.path.join(MODELS_DIR, 'manipulation_model.pkl'))
    joblib.dump(vec, os.path.join(MODELS_DIR, 'manipulation_vectorizer.pkl'))
    return metrics


def train_all_models():
    print("Generating training data...")
    texts, sent_labels, sarc_labels, manip_labels = generate_dataset()
    # Merge college-specific data
    ct, cs, csc, cm = generate_college_dataset()
    texts = texts + ct
    sent_labels = sent_labels + cs
    sarc_labels = sarc_labels + csc
    manip_labels = manip_labels + cm
    print(f"Training on {len(texts)} samples (general + college domain)...")
    print("  → Sentiment model...")
    s = train_sentiment_model(texts, sent_labels)
    print("  → Sarcasm model...")
    sc = train_sarcasm_model(texts, sarc_labels)
    print("  → Manipulation model...")
    m = train_manipulation_model(texts, manip_labels)
    return {'sentiment': s, 'sarcasm': sc, 'manipulation': m}


def models_exist():
    required = [
        'sentiment_model.pkl','sentiment_vectorizer.pkl','sentiment_encoder.pkl',
        'sarcasm_model.pkl','sarcasm_vectorizer.pkl',
        'manipulation_model.pkl','manipulation_vectorizer.pkl'
    ]
    return all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in required)


def generate_college_dataset():
    """College/WhatsApp group specific training data."""

    college_positive = [
        "Got selected for the Google internship! Best day of my life!",
        "Amazing workshop today learned so much highly recommend to everyone!",
        "Really enjoyed the guest lecture very informative and inspiring!",
        "Best college experience ever the faculty here is truly world class!",
        "Got my scholarship approved so grateful and excited for this opportunity!",
        "Placement drive went amazing got offer from top company!",
        "Lab session today was excellent learned a lot of practical things!",
        "Professor explained the concept so well finally understood it clearly!",
        "College fest was absolutely amazing had the best time ever!",
        "Really happy with my semester results worked hard and it paid off!",
    ]

    college_negative = [
        "Just failed my exam feeling really hopeless and devastated right now.",
        "This course is absolutely terrible worst semester of my entire life.",
        "Horrible canteen food again this is completely unacceptable every day.",
        "Feeling very depressed and anxious about upcoming exams and placements.",
        "Lost my internship opportunity because of unfair marking criteria.",
        "The lab equipment is broken again and nobody seems to care at all.",
        "Worst college ever zero placements poor faculty and useless management.",
        "Completely frustrated with the administration they never respond properly.",
        "Attendance shortage now and I cannot appear for exams feeling terrible.",
        "Fee hike again but facilities keep getting worse this is outrageous!",
    ]

    college_neutral = [
        "For non technical events call Kartik ECE",
        "After payment send screenshot to Saharsh",
        "PTM scheduled from 30-03-2026 to 04-04-2026",
        "ML lab Mid-1 submit record observation and assistant file",
        "PPT topics given submit hardcopy before deadline",
        "Cybersecurity workshop group joining info shared",
        "Remind faculty to give attendance before Friday",
        "Submit PPT batch completion details to coordinator",
        "Only D6 submitted IoT PPT rest please submit today",
        "IoT assignment submission deadline extended by two days",
        "EduSkills Virtual Internship Cohort-16 announcement",
        "Mini project presentation scheduled for next week",
        "All students requested to attend the seminar tomorrow",
        "Be ready by 1 PM in smart room for the demo session",
        "Leave request submitted due to fever and medical issue",
        "No absentees recorded for today's session",
        "Hall ticket download link shared on college portal",
        "Internal marks uploaded check your portal for details",
        "Library will remain closed on Saturday for maintenance",
        "Timetable for next week posted on notice board",
    ]

    college_sarcastic = [
        "Oh wow another assignment due tomorrow so much fun!",
        "Yeah sure because we definitely have nothing else to do right now.",
        "Great another deadline changed at the last minute really helpful!",
        "Oh absolutely love surprise tests with zero notice fantastic teaching!",
        "Sure changing the syllabus one week before exams makes total sense.",
        "Oh sure the WiFi works perfectly can definitely submit assignments online!",
        "Wow cancelled class announced 2 minutes before very professional indeed!",
        "Yeah right attendance will definitely be marked properly this time.",
        "Oh brilliant idea to schedule 3 exams on the same day really thoughtful!",
        "Wow love how the portal crashes exactly when assignments are due amazing!",
        "Oh yes because power cuts during online exams are completely normal right?",
        "Sure because 8am classes on Monday are great for student productivity.",
        "Wow the projector works perfectly as always absolutely love this college.",
        "Yeah the exam timetable released one day before is super convenient.",
        "Oh great internal marks updated after two months how efficient!",
        "Love how the assignment portal goes down on the submission day every time.",
        "Wow yet another surprise test what a wonderful way to motivate students.",
        "Oh definitely the college wifi is the best never had any issues ever.",
        "Sure because answering 10 assignments in one week is totally reasonable.",
        "Yeah right the canteen food is absolutely delicious best food ever.",
    ]

    college_not_sarcastic = [
        "The assignment is due tomorrow please submit on time.",
        "Class cancelled today due to faculty meeting rescheduled next week.",
        "Please mark attendance before leaving the classroom today.",
        "The exam schedule has been updated check the notice board.",
        "WiFi is slow today IT team is working on fixing it.",
        "Portal will be down for maintenance from 10pm to 12am tonight.",
        "Internal marks published login to check your scores.",
        "Please submit your project reports by end of this week.",
        "Guest lecture rescheduled to next Monday at 10am in seminar hall.",
        "Timetable changed for this week due to national holiday on Friday.",
    ]

    college_manipulative = [
        "URGENT College fest registration closes tonight Pay now or miss out forever!",
        "Share this before admin deletes it Free internship certificates for everyone!",
        "SHOCKING What your professor is not telling you about the exam pattern!",
        "Act now Limited seats Pay registration fee immediately or lose your spot!",
        "Wake up students They are hiding placement data from you Share before removed!",
        "FREE internship certificate guaranteed Click now before deadline midnight!",
        "BREAKING College management hiding fee hike from students Share now!",
        "Doctors hate this study trick Score 100 percent in any exam guaranteed!",
        "URGENT WARNING Your exam hall ticket will be cancelled Pay fine immediately!",
        "Share before they delete Free placement guarantee for all final year students!",
        "EXPOSED What toppers actually do that professors hide from average students!",
        "ACT NOW Last chance to register Spots filling fast Do not miss this!",
        "Guaranteed job placement in 30 days Click now before slots fill up!",
        "ALERT Your college ID will be deactivated unless you verify immediately!",
        "Secret study method professors ban Click before it gets removed tonight!",
        "WARNING Exam paper leaked share quickly before they take it down!",
        "100 percent job guarantee course limited seats pay now or regret forever!",
        "They are hiding the real syllabus share this with every student now!",
        "URGENT your scholarship will be cancelled verify your details immediately!",
        "Free laptop scheme for students act now before government removes offer!",
    ]

    college_not_manipulative = [
        "Registration for the cultural fest is open until Friday 5pm.",
        "Internship opportunities posted on the placement portal this week.",
        "Check the college website for updated exam schedule and hall tickets.",
        "Scholarship applications are open until the end of this month.",
        "New batch of laptops available in the computer lab for student use.",
        "Placement drive scheduled next week for third and final year students.",
        "Fee payment portal is open for the upcoming semester enrollment.",
        "Workshop on cloud computing open for all students register by Thursday.",
        "Library has added new books to the collection check the catalog online.",
        "Student council elections will be held next month nominations open now.",
    ]

    texts = (college_positive + college_negative + college_neutral +
             college_sarcastic + college_not_sarcastic +
             college_manipulative + college_not_manipulative)

    np_ = len(college_positive)
    nn_ = len(college_negative)
    nne_ = len(college_neutral)
    ns_ = len(college_sarcastic)
    nns_ = len(college_not_sarcastic)
    nm_ = len(college_manipulative)
    nnm_ = len(college_not_manipulative)

    sentiment_labels = (
        ['positive']*np_ + ['negative']*nn_ + ['neutral']*nne_ +
        ['negative']*10 + ['neutral']*10 +
        ['neutral']*nns_ +
        ['negative']*10 + ['neutral']*10 +
        ['neutral']*nnm_
    )

    sarcasm_labels = (
        [0]*np_ + [0]*nn_ + [0]*nne_ +
        [1]*ns_ + [0]*nns_ +
        [0]*nm_ + [0]*nnm_
    )

    manipulation_labels = (
        [0]*np_ + [0]*nn_ + [0]*nne_ +
        [0]*ns_ + [0]*nns_ +
        [1]*nm_ + [0]*nnm_
    )

    min_len = min(len(texts), len(sentiment_labels), len(sarcasm_labels), len(manipulation_labels))
    return texts[:min_len], sentiment_labels[:min_len], sarcasm_labels[:min_len], manipulation_labels[:min_len]
