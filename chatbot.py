
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faqs = {
    "What is this application about?":
        "This application connects customers with skilled and verified artisans for repair and maintenance services.",

    "How does the application work?":
        "Create an account, select a service, describe your problem and location, then choose an artisan.",

    "Is the application free to use?":
        "Creating an account and browsing artisans is free. Other charges depend on the platform's pricing policy.",

    "Which locations does the application cover?":
        "The application is designed to connect customers and artisans across different states in Nigeria.",

    "What types of services can I find?":
        "You can find electricians, plumbers, carpenters, cleaners, painters, ac installation and repair technicians, appliance repair technicians, general maintenance and other professionals.",

    "How do I find an artisan near me?":
        "Select your required service and provide your location to find artisans serving your area.",

    "How do I know if an artisan is qualified?":
        "Check the artisan's skills, experience, verification status and customer reviews.",

    "Can I see an artisan's previous work?":
        "Yes. Artisans can upload pictures and videos of their previous projects where available.",

    "Can I compare different artisans?":
        "Yes. Compare their ratings, experience, availability and quotations.",

    "How do I book an artisan?":
        "Select an artisan, describe the job, provide your location and submit your booking request.",

    "How much will an artisan charge?":
        "The cost depends on the type of repair, materials, labour and location. Request a quotation before agreeing.",

    "Can I negotiate the price?":
        "Yes. You can discuss the quotation with the artisan before accepting it.",

    "How do I pay for a service?":
        "Use the payment methods supported by the application and follow its approved payment instructions.",

    "What happens if an artisan collects money but fails to complete the job?":
        "Report the incident through the support section and provide your booking details and payment evidence.",

    "What if I cannot find an artisan in my location?":
        "Expand your search radius or submit a service request so available artisans can respond.",

    "Can I cancel a booking?":
        "Yes. You can cancel a booking according to the platform's cancellation policy.",

    "What if an artisan does not show up?":
        "Contact the artisan through the application. If unsuccessful, report the missed appointment to customer support.",

    "Can I report an artisan who provides poor-quality services?":
        "Yes. Customers can report an artisans, and artisans can report a customers. Submit a complaint through your completed booking and explain your experience.",

    "Can the chatbot identify appliance problems?":
        "Yes. It can suggest possible faults from descriptions or images, but a professional inspection may be necessary.",

    "Can I use the application in my local language?":
        "The application aims to support English, as it is the widely used language across Nigeria."
}

questions = list(faqs.keys())
answers = list(faqs.values())

# Convert questions into numerical vectors
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english"
)

vectors = vectorizer.fit_transform(questions)

def chatbot(user_input):

    user_vector = vectorizer.transform([user_input])

    scores = cosine_similarity(user_vector, vectors)

    best_match = scores.argmax()

    confidence = scores[0][best_match]

    if confidence < 0.15:
        return "Sorry, I couldn't understand your question. Please rephrase it or contact customer support."

    return answers[best_match]

if __name__ == "__main__":
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            print("Chatbot: Goodbye!")
            break
        print("Chatbot:", chatbot(user_input))