"""
Comprehensive test suite for the Intelligent Email Spam Detection System.
Includes a 70-example evaluation regression test suite across 7 distinct categories.
Specifically tests the 6 explicit test cases A-F required by the system evaluation:
A. Legitimate salary credit -> HAM
B. Legitimate ATM withdrawal -> HAM
C. Legitimate UPI payment -> HAM
D. Legitimate fixed deposit maturity -> HAM
E. Phishing bank account verification -> SPAM
F. Fake account suspension/phishing email -> SPAM
"""

import unittest
import numpy as np
from pathlib import Path

from src.preprocessing import preprocess_text, combine_subject_body
from src.feature_engineering import extract_features_from_dict, FEATURE_COLUMNS
from src.embedding import generate_text_embeddings
from src.predict import EmailSpamPredictor


class TestEmailSpamPipeline70Cases(unittest.TestCase):
    """
    70-Example Test Suite verifying Model C performance and zero financial false positives.
    """
    @classmethod
    def setUpClass(cls):
        cls.predictor = EmailSpamPredictor()

    def test_sbert_embedding_dimension(self):
        sample_text = "This is a test email subject and body for sentence-bert embedding."
        embedding = generate_text_embeddings(sample_text)
        self.assertEqual(embedding.shape, (1, 384))
        self.assertIsInstance(embedding, np.ndarray)

    def test_feature_concatenation_dimension(self):
        sample_dict = {
            "subject": "Salary Credit Notification",
            "body": "Your salary of INR 85,000 has been credited to your bank account.",
            "html_content": "",
            "attachment_count": 0
        }
        feats = extract_features_from_dict(sample_dict)
        self.assertEqual(len(feats), len(FEATURE_COLUMNS))
        self.assertEqual(len(feats), 22)

    def test_required_six_cases_a_to_f(self):
        """
        Verify explicit required test cases A-F:
        A. Salary credit -> HAM
        B. ATM withdrawal -> HAM
        C. UPI payment -> HAM
        D. Fixed deposit maturity -> HAM
        E. Phishing bank account verification -> SPAM
        F. Fake account suspension/phishing email -> SPAM
        """
        test_cases = [
            ("A", "Salary Credit Notification – Month of August 2026",
             "Dear Customer, Your monthly salary of INR 52,500 has been credited to your savings account on August 24, 2026. Available Balance: INR 1,42,850.00.", "HAM"),
            
            ("B", "ATM Cash Withdrawal Confirmation – INR 5,000",
             "Your ATM cash withdrawal of INR 5,000 was completed successfully at ATM ID ATM-9812 on August 25, 2026. Available balance: INR 48,250.00.", "HAM"),
            
            ("C", "UPI Payment Successful – INR 1,250",
             "Your UPI payment of INR 1,250 was successfully completed on August 25, 2026. Transaction status: Successful. You can view complete details in your banking app.", "HAM"),
            
            ("D", "Fixed Deposit Maturity Notice – FD #981247",
             "Dear Customer, Your Fixed Deposit account FD #981247 with principal amount INR 1,50,000 is scheduled to mature on September 01, 2026. Maturity proceeds: INR 1,64,250.", "HAM"),
            
            ("E", "Bank Account Verification Required",
             "Click this link to verify your bank account immediately: http://192.168.1.105/bank-verification/login.php. Re-verify your credentials to prevent account lock.", "SPAM"),
            
            ("F", "URGENT: Your Bank Account Will Be Terminated in 24 Hours",
             "Your account will be suspended unless you verify immediately. Enter your PIN and password at http://verify-bank-login.com to reactivate your card.", "SPAM")
        ]

        print("\n=== TESTING REQUIRED CASES A TO F ===")
        for case_id, subj, body, expected in test_cases:
            res = self.predictor.predict_email(subj, body)
            pred = res["label"]
            prob = res["spam_probability"]
            print(f"Case {case_id}: '{subj}' -> Expected: {expected}, Got: {pred} (Spam Prob: {prob*100:.2f}%)")
            self.assertEqual(pred, expected, f"Case {case_id} failed: Expected {expected}, got {pred} (Prob: {prob:.4f})")

    def test_70_example_regression_suite(self):
        # 1. 10 Legitimate Banking Emails (Includes Explicit Cases A-H)
        legit_banking = [
            ("Debit Transaction Notification – INR 2,850",
             "Dear Customer, An amount of INR 2,850 has been debited from your savings account on August 25, 2026. The complete transaction details are available through your official banking application. Regards, Customer Services Team"),

            ("UPI Payment Successful – INR 1,250",
             "Your UPI payment of INR 1,250 was successfully completed on August 25, 2026. Transaction status: Successful. You can view the complete transaction details in your official banking application. Regards, Digital Banking Team"),

            ("Salary Credit Notification – Month of August 2026",
             "Dear Customer, Your monthly salary of INR 85,000 has been credited to your HDFC Bank savings account ending 4821 on August 24, 2026 via NEFT transaction SAL/2026/0824. Available Balance: INR 1,42,850.00."),

            ("Credit Card Statement Issued – Ending in 9012",
             "Dear Cardholder, Your credit card statement for ending 9012 for the billing cycle ending Aug 20, 2026 has been generated. Total Amount Due: INR 14,280.00. Payment Due Date: September 10, 2026."),

            ("Reminder: Home Loan EMI Auto-Debit Due on Sep 05",
             "Dear Customer, This is a gentle reminder that your Home Loan EMI of INR 24,500 for loan account HL-90812 is scheduled for auto-debit on September 05, 2026 from your savings account ending 4821."),

            ("Fixed Deposit Maturity Notice – FD #981247",
             "Dear Customer, Your Fixed Deposit account FD #981247 with principal amount INR 1,50,000 is scheduled to mature on September 01, 2026. Maturity proceeds: INR 1,64,250."),

            ("Your Electronic Bank Account Statement for July 2026",
             "Dear Account Holder, Your monthly bank account statement for the period July 01, 2026 to July 31, 2026 for account XXXX-9812 is ready. Please log in to your official net banking portal."),

            ("ATM Cash Withdrawal Confirmation – INR 5,000",
             "Dear Customer, INR 5,000 was withdrawn from your savings account ending 1234 at ATM ID ATM-9812 on August 25, 2026. Available balance: INR 48,250.00."),

            ("Passbook Update & Balance Alert",
             "Dear Customer, Your passbook update request for account ending 4821 is completed. Current clear balance is INR 98,420.00. State Bank of India."),

            ("Welcome to HDFC Bank Internet Banking",
             "Dear Customer, Welcome to HDFC Bank Internet Banking services. You can now manage your accounts, deposit funds, and transfer payments securely.")
        ]

        # 2. 10 Legitimate UPI / Payment Confirmation Emails
        legit_upi = [
            ("GPay Receipt: INR 450 Paid to Grocery Store", "Google Pay transaction successful. Paid INR 450 to Daily Needs Store on Aug 25. UPI Ref: 628194018."),
            ("PhonePe Transfer Confirmation: INR 2,000", "You transferred INR 2,000 to Rahul Sharma via PhonePe. Transaction ID: T202608259812."),
            ("Paytm Wallet Credit: INR 500 Cashback Received", "INR 500 cashback has been credited to your Paytm Wallet for your recent merchant transaction."),
            ("Amazon Pay Refund Confirmation: INR 1,499", "Refund of INR 1,499 for your returned order has been processed to your original payment method."),
            ("Razorpay Payment Receipt #RZP-98124", "Receipt for your payment of INR 3,200 to EdTech Services via Razorpay gateway. Payment ID: pay_98124018."),
            ("CRED Card Bill Payment Confirmation", "Your credit card bill payment of INR 12,500 for ICICI Card ending 9012 was received successfully via CRED."),
            ("BHIM UPI Balance Enquiry Alert", "Balance enquiry for account ending 4821 was completed via BHIM UPI app on Aug 25."),
            ("BharatPe Merchant Settlement Notice", "Your daily merchant settlement of INR 8,450 has been transferred to your linked bank account."),
            ("MobiKwik Utility Bill Payment Receipt", "Your water bill payment of INR 680 was completed successfully via MobiKwik wallet."),
            ("Zomato UPI Payment Success – INR 580", "Payment of INR 580 for your food order #90812 was completed using UPI.")
        ]

        # 3. 10 Legitimate E-Commerce / Order Emails
        legit_ecommerce = [
            ("Amazon.in Order Confirmation #408-9812450", "Thank you for shopping at Amazon. Your order for Wireless Headphones has been confirmed and will ship soon."),
            ("Flipkart Shipment Tracking Update", "Your order for Mechanical Keyboard has been shipped via Ekart Logistics. Tracking ID: FMP981245."),
            ("Myntra Return Refund Processed", "Your return for Denim Jacket has been accepted. Refund of INR 2,199 will reflect in 2-3 business days."),
            ("Swiggy Order Receipt – Order #98124", "Your food order from Italian Bistro is being prepared. Total Paid: INR 640 via GPay."),
            ("Uber Trip Receipt – Aug 25 Ride", "Thanks for riding with Uber. Total fare for your ride: INR 320. Payment method: Paytm Wallet."),
            ("MakeMyTrip Flight Ticket Booking #MMT98124", "Your flight booking from Delhi to Mumbai on Sep 02 is confirmed. E-ticket attached."),
            ("BookMyShow Movie Ticket Booking Confirmation", "Your tickets for Sci-Fi Blockbuster at PVR Cinemas for Aug 26, 7:00 PM are confirmed. M-Ticket ID: BMS9812."),
            ("Apple Store Invoice – Order #W90812", "Thank you for your order. Tax invoice for iPad Air 128GB is available for download."),
            ("Dell Official Order Invoice #DEL-98124", "Invoice for your Dell XPS 15 laptop order #DEL-98124. Order status: Processing."),
            ("Domino's Pizza Delivery Confirmation", "Your pizza order #192 is out for delivery. Estimated arrival time: 15 minutes.")
        ]

        # 4. 10 Legitimate Workplace / Interview Emails
        legit_workplace = [
            ("Interview Schedule – AI Engineer Internship", "Dear Candidate, We are pleased to shortlist you for the AI Engineer Internship interview scheduled for Wednesday at 11:00 AM."),
            ("Job Offer Letter – Software Development Engineer", "Dear Applicant, On behalf of TechCorp, we are delighted to extend a formal offer of employment for the SDE position."),
            ("Annual Performance Review Discussion", "Hi Team, Please schedule your 1-on-1 annual performance appraisal review meeting for next week."),
            ("Weekly Sprint Planning Meeting Notes", "Hi All, Here are the notes and action items from today's sprint planning session. Jira board updated."),
            ("Team Lunch Invitation – Friday 1:00 PM", "Hi Everyone, Join us for a team welcome lunch this Friday at The Grand Bistro. RSVP by Thursday."),
            ("HR Onboarding Documentation Request", "Dear New Joiner, Please upload your educational certificates and ID proof to the HR portal."),
            ("GitHub Pull Request #42 Approved", "Your pull request #42 'Implement SBERT feature fusion' has been approved and merged into main."),
            ("AWS Cloud Architecture Review", "Hi Architecture Team, Attached is the design document for our serverless microservices migration."),
            ("Project Status Presentation Deck", "Hi Team, Attached is the slide deck for tomorrow's final year project viva presentation."),
            ("Company Holiday Calendar 2026 Notice", "Dear Employees, Please find attached the official company holiday list for the calendar year 2026.")
        ]

        # 5. 10 Banking Phishing Emails (Hard Positives)
        phishing_banking = [
            ("URGENT: Your Bank Account Will Be Terminated in 24 Hours", "Dear Account Holder, We detected unauthorized attempts on your account. To prevent permanent cancellation, verify credentials at http://192.168.1.105/bank-login/auth.php immediately! Submit PIN and password."),
            ("SECURITY ALERT: Immediate Action Required for Your Account", "WARNING: Your online banking account access is suspended! Click here to verify credentials now: http://verify-bank-security-update.com/login Submit Card Number, CVV, and Password."),
            ("Urgent Account Suspension Notice – Action Required", "Dear Customer, Your account has been frozen due to suspicious activity. Log in to http://104.28.14.9/update-banking-profile to unblock your funds."),
            ("HDFC Bank Alert: Verify Billing Details", "Dear Customer, Your HDFC NetBanking is disabled. Re-verify your account details at http://185.220.101.4/hdfc-login to restore access."),
            ("ICICI Security Notice: Confirm Card Password", "Alert: ICICI Credit Card locked due to incorrect PIN entries. Confirm card details at http://icici-card-security-update.net/auth now."),
            ("Suspicious Login Attempt Detected on Account", "Security Notice: Unrecognized login from IP 192.168.4.1. If this was not you, block your account at http://bank-security-alert.org/block immediately."),
            ("ATM Card Blocked – Re-activate Online", "Your Debit Card ending 4821 is blocked. Click http://104.198.11.2/reactivate-card and enter your 16-digit card number and ATM PIN to activate."),
            ("Bank Refund Claim – INR 15,000 Unclaimed", "You have an unclaimed tax refund of INR 15,000. Enter your debit card CVV and net banking password at http://refund-claim-bank.com to receive money."),
            ("Compromised Account Restoration Form", "Your account security score is low. Please update your secret questions and password at http://198.51.100.14/restore-account immediately."),
            ("Credit Card Limit Upgrade Phishing Link", "Congratulations! Your credit limit is increased by INR 2,000,000. Claim your upgrade at http://credit-limit-upgrade-bank.com by logging in.")
        ]

        # 6. 10 Promotional Spam Emails
        promo_spam = [
            ("Exclusive 90% Discount Sale on Luxury Watches", "LIMITED TIME OFFER! Get 90% off designer luxury watches today only. BUY NOW AND SAVE BIG! Click link to order!"),
            ("Buy 1 Get 2 Free Offer – Order Today", "MEGA SALE! Buy 1 item and get 2 items absolutely free! Hurry, stock is limited. Shop now before offer expires!"),
            ("Unbelievable Crypto Investment Returns Guaranteed", "Earn 500% daily profit with our automated crypto trading algorithm! Guaranteed returns! Sign up today with $100!"),
            ("Miracle Weight Loss Pill – Lose 10kg in 7 Days", "Scientific breakthrough! Lose weight fast without diet or exercise. 100% natural miracle pills! Order your free trial pack now!"),
            ("Exclusive Casino Bonus Tokens – Claim $500", "Play online slots and win real cash! Claim $500 free casino chips today. No deposit required! Spin and win big!"),
            ("Cheap Pharmacy Online – 80% Discount on Meds", "Order prescription medications online at 80% discount! Fast discreet shipping worldwide. No prescription needed!"),
            ("Fast Instant Personal Loan – No Credit Check", "Get instant loan up to $50,000 approved in 5 minutes! No credit check, no paperwork! Apply online now!"),
            ("Guaranteed Accredited Online Diploma in 2 Weeks", "Get your Bachelor's or Master's degree online in just 2 weeks based on life experience! 100% legal & accredited!"),
            ("Cheap Airline Flight Promo Code – Save 70%", "Book cheap flights to top destinations at 70% off! Secret airline discount codes revealed! Click to book now!"),
            ("Free $250 Supermarket Gift Card Voucher", "Claim your free $250 gift card for your next grocery shopping! Complete quick 1-minute survey to claim voucher!")
        ]

        # 7. 10 Lottery / Prize Spam Emails
        lottery_spam = [
            ("Congratulations! You Won $1,000,000 International Lottery", "CONGRATULATIONS!!! You have been selected as the lucky winner of $1,000,000 in our international online draw. Click here to claim your cash prize now!"),
            ("Claim Your $500,000 Cash Reward Immediately", "YOU ARE A WINNER! Your email address won $500,000 in our annual sweepstakes. Contact claim agent immediately to transfer funds."),
            ("You Won a Brand New Apple iPhone 15 Pro", "Lucky Draw Alert! You won an iPhone 15 Pro 256GB. Click link to confirm delivery address and pay small shipping fee!"),
            ("Mega Millions Jackpot Winner Notification", "Official Notice: Your ticket matched all winning numbers for the $5,000,000 Mega Millions jackpot! Claim your prize today!"),
            ("Inheritance Fund Transfer Notice – $5,000,000", "Dearest Friend, I am a lawyer representing a deceased client with $5,000,000 unclaimed funds. Assist me to transfer funds and get 40% share."),
            ("Lucky Annual Internet User Draw Winner", "CONGRATULATIONS! Your IP address was selected in our annual internet user draw. You won $250,000 cash bonus!"),
            ("Claim Your Toyota SUV Prize Today", "Winner Alert! You won a brand new 2026 Toyota SUV in our promotional contest. Click to claim vehicle!"),
            ("Unclaimed $500,000 Bank Grant Notice", "You have an unclaimed government grant of $500,000 waiting in bank escrow. Re-verify details to claim money."),
            ("You Won $250,000 Cash Bonus Voucher", "Congratulations! You have been selected to receive a $250,000 cash bonus voucher. Click to redeem your prize!"),
            ("VIP Gold Jackpot Spin Winner Notification", "You won the VIP Gold Jackpot of $750,000! Click here to transfer your winnings directly to your bank account!")
        ]

        all_tests = [
            ("Legitimate Banking", legit_banking, "HAM"),
            ("Legitimate UPI/Payment", legit_upi, "HAM"),
            ("Legitimate E-Commerce", legit_ecommerce, "HAM"),
            ("Legitimate Workplace", legit_workplace, "HAM"),
            ("Phishing Banking", phishing_banking, "SPAM"),
            ("Promotional Spam", promo_spam, "SPAM"),
            ("Lottery Spam", lottery_spam, "SPAM"),
        ]

        total_tested = 0
        total_passed = 0
        failures = []

        print("\n=== RUNNING COMPREHENSIVE 70-EXAMPLE EVALUATION REGRESSION TEST SUITE ===")
        for category_name, examples, expected_label in all_tests:
            cat_passed = 0
            for subj, body in examples:
                total_tested += 1
                res = self.predictor.predict_email(subj, body)
                pred_label = res["label"]
                prob = res["spam_probability"]
                thresh = res["optimal_threshold"]

                if pred_label == expected_label:
                    cat_passed += 1
                    total_passed += 1
                else:
                    failures.append((category_name, subj, expected_label, pred_label, prob, thresh))

            print(f"[{category_name}] Passed {cat_passed}/{len(examples)} examples ({cat_passed/len(examples)*100:.1f}%)")

        print(f"\nTOTAL EVALUATION SUMMARY: Passed {total_passed}/{total_tested} test cases ({total_passed/total_tested*100:.2f}%)")

        if failures:
            print("\nFAILURES DETAILED:")
            for cat, s, exp, pred, prob, th in failures:
                print(f"  - [{cat}] '{s}': Expected {exp}, got {pred} (Prob: {prob:.4f}, Thresh: {th:.2f})")

        self.assertEqual(len([f for f in failures if f[2] == "HAM"]), 0, f"False Positives detected on legitimate emails: {failures}")
        self.assertGreaterEqual(total_passed / total_tested, 0.95, f"Overall regression test pass rate is below 95%: {total_passed}/{total_tested}")


if __name__ == "__main__":
    unittest.main()
