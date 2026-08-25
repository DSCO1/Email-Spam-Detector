"""
Test suite for the Email Spam Detection System.
"""

import unittest
import numpy as np
from pathlib import Path

from src.preprocessing import preprocess_text, combine_subject_body
from src.feature_engineering import extract_features_from_dict, FEATURE_COLUMNS
from src.embedding import generate_text_embeddings
from src.predict import EmailSpamPredictor


class TestEmailSpamPipeline70Cases(unittest.TestCase):
    """Regression test suite for model inference and feature extraction."""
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
        self.assertEqual(len(feats), 24)

    def test_required_six_cases_a_to_f(self):
        """Test required benchmark cases A through F."""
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
        legit_banking = [
            ("Debit Transaction Notification – INR 2,850",
             "Dear Customer, An amount of INR 2,850 has been debited from your savings account on August 25, 2026. The complete transaction details are available through your official banking application. Regards, Customer Services Team"),
            ("ATM Cash Withdrawal Confirmation – INR 5,000",
             "Dear Customer, Your ATM cash withdrawal of INR 5,000 was completed successfully at ATM ID ATM-9812 on August 25, 2026. Available balance: INR 48,250.00. If you did not perform this transaction, please call our 24x7 helpline."),
            ("Fixed Deposit Maturity Notification",
             "Dear Customer, Your Fixed Deposit of INR 2,00,000 has matured on August 25, 2026. The maturity amount of INR 2,34,500 including interest has been credited to your savings account ending 4821."),
            ("UPI Payment Successful – INR 1,250",
             "Your UPI payment of INR 1,250 was successfully completed on August 25, 2026. Paid to: Swiggy. You can view the complete transaction details in your official banking application."),
            ("Monthly Salary Credit – Month of August 2026",
             "Dear Customer, Your monthly salary of INR 85,000 has been credited to your savings account ending 4821 on August 24, 2026 via NEFT transaction. Available Balance: INR 1,42,850.00."),
            ("Loan EMI Payment Confirmation",
             "Dear Customer, Your Home Loan EMI of INR 24,500 for Account #HL-99214 has been processed successfully via auto-debit on August 25, 2026. Remaining principal: INR 18,40,000."),
            ("Interest Credited to Savings Account",
             "Dear Customer, Quarterly savings account interest of INR 1,420 has been credited to your account ending 4821 for Q2 FY2026-27 on August 25, 2026."),
            ("Credit Card Bill Statement – August 2026",
             "Dear Customer, Your HDFC Bank Credit Card statement for August 2026 is ready. Total Amount Due: INR 14,250. Minimum Amount Due: INR 1,425. Due Date: September 10, 2026."),
            ("NEFT Fund Transfer Confirmation",
             "Dear Customer, NEFT transfer of INR 15,000 to Beneficiary Rahul Mehta (Account ending 9921) was completed successfully on August 25, 2026. Reference No: NEFT202608250012."),
            ("Account Balance Summary Alert",
             "Dear Customer, Your closing balance for savings account ending 4821 on August 25, 2026 is INR 1,42,850.00. Thank you for banking with HDFC Bank.")
        ]

        legit_upi = [
            ("Google Pay: Payment of INR 450 to Starbucks", "UPI transaction of INR 450.00 to Starbucks Coffee India was successful on Aug 25, 2026. UPI Ref: 423910582910."),
            ("PhonePe: Money Sent to Priya Sharma", "You have successfully sent INR 2,000 to Priya Sharma via PhonePe on Aug 25, 2026. UPI Transaction ID: P260825102938."),
            ("Paytm UPI Auto-Pay Execution", "Your Paytm UPI Auto-pay of INR 299 for Netflix Subscription was executed successfully on Aug 25, 2026."),
            ("Amazon Pay UPI Cashback Credited", "Cashback of INR 50 has been credited to your bank account ending 4821 via Amazon Pay UPI."),
            ("BHIM UPI Balance Inquiry Request", "Balance inquiry for your account ending 4821 via BHIM UPI was completed successfully. Available Balance: INR 1,42,850.00."),
            ("UPI Auto-Debit Reminder: Electricity Bill", "Reminder: UPI Auto-debit of INR 3,450 for Tata Power Electricity Bill will take place on Aug 28, 2026."),
            ("CRED UPI Payment Received", "Payment of INR 12,450 towards your credit card bill via CRED UPI was successfully processed on Aug 25, 2026."),
            ("WhatsApp Pay: Payment Received from Alex", "Alex sent you INR 500 via WhatsApp Pay. Transaction ID: WAP202608250912."),
            ("UPI Mandate Created Successfully", "UPI Mandate of INR 5,000 for Zerodha Broking Mutual Fund SIP created successfully. Mandate ID: U20260825001."),
            ("SBI YONO UPI Transfer Notification", "SBI YONO: INR 1,800 debited from account 4821 for UPI payment to Merchant D-Mart on Aug 25, 2026.")
        ]

        legit_ecommerce = [
            ("Your Amazon.in order #408-1928371-1029384 has shipped!", "Good news! Your item 'Logitech MX Master 3S Wireless Mouse' has shipped and will arrive tomorrow by 8 PM."),
            ("Flipkart: Order Delivered Successfully", "Your order containing 'Samsung Galaxy Tab S9' was delivered today at 2:15 PM. Thank you for shopping with Flipkart!"),
            ("Zomato: Your food order is on the way!", "Rider Amit is arriving in 12 minutes with your order from Punjab Grill. Track live status in the Zomato app."),
            ("Swiggy Instamart Order Invoice", "Here is your tax invoice for Swiggy Instamart order #IN20260825-99. Total items: 6. Amount paid: INR 640."),
            ("Uber Trip Receipt - Tuesday morning", "Thank you for riding with Uber. Total fare: INR 342. Pick up: Indiranagar, Drop: MG Road. Driver: Rajesh."),
            ("MakeMyTrip Flight Booking Confirmation", "Your flight ticket from New Delhi (DEL) to Mumbai (BOM) on Sep 10, 2026 is confirmed. PNR: MMT892147."),
            ("BookMyShow Ticket E-Confirmation", "Your 2 tickets for 'Inception IMAX 70mm' at PVR Select CITYWALK for Friday 7:00 PM are confirmed. M-Ticket ID: BMS99120."),
            ("Myntra: Return Picked Up Successfully", "Item 'Nike Running Shoes Size 10' picked up. Refund of INR 3,999 will be credited within 48 hours."),
            ("Urban Company Service Scheduled", "Your AC Servicing appointment is confirmed for tomorrow Aug 26 at 11:00 AM. Technician: Suresh Kumar."),
            ("Nykaa Order Dispatch Update", "Your order #NYK-881920 containing skincare essentials has been dispatched via BlueDart courier.")
        ]

        legit_workplace = [
            ("Q3 Engineering Strategy & Roadmap Meeting Notes", "Hi team, attached are the summary notes and action items from yesterday's Q3 technical planning session."),
            ("Sprint 14 Retrospective & Planning Agenda", "Please add your retro items to the Miro board before our 3 PM meeting today. Focus areas: test coverage & deployment speed."),
            ("System Architecture Review: SBERT Integration", "Hi all, please review the proposed architecture doc for combining SBERT embeddings with tabular features before Thursday's review."),
            ("Quarterly All-Hands Meeting Invitation", "Join us this Friday at 4:00 PM IST for our Q3 Engineering & Product All-Hands meeting. Zoom link in calendar invite."),
            ("Pull Request #142 Merged into Main", "PR #142 'Add hard-negative financial dataset augmentation' was reviewed, approved, and merged into main branch."),
            ("Weekly Python Code Refactoring Sync", "Hi team, let's sync up on clean code guidelines, docstring formatting, and type annotation standards for our ML codebase."),
            ("Security Awareness & Compliance Training", "Reminder to complete the annual corporate cybersecurity awareness module on the internal portal by end of month."),
            ("Database Maintenance Window Notice", "Scheduled maintenance on staging PostgreSQL database tonight from 1:00 AM to 3:00 AM UTC. No production impact."),
            ("New Team Member Onboarding: Welcome Ananya!", "Please join us in welcoming Ananya Roy to the Data Science team as Senior ML Engineer starting today!"),
            ("Performance Appraisal Cycle Self-Evaluation", "The H2 self-evaluation portal is now open. Please complete your goals and achievements submission by September 15.")
        ]

        phishing_banking = [
            ("URGENT: Your Bank Account Will Be Terminated in 24 Hours",
             "Dear Account Holder, We detected suspicious unauthorized attempts on your bank account. Your account has been temporarily locked. To prevent permanent cancellation, you must verify your identity immediately by clicking the secure link below: http://192.168.1.105/bank-verification-login/auth.php Enter your account number, online banking password, and ATM PIN to restore access."),
            ("Account Suspended – Immediate Verification Required",
             "Dear Customer, Your bank account has been suspended due to unusual login activity. To restore immediate access, verify your credentials at http://secure-bank-verify-now.com/login. Failure to verify within 12 hours will result in permanent closure."),
            ("Your Debit Card Has Been Blocked – Click to Reactivate",
             "Alert: Debit card ending 4821 blocked due to security alert. Enter your card number, expiry, CVV, and ATM PIN at http://192.168.2.45/card-unblock to restore instantly."),
            ("Income Tax Refund Pending – Claim INR 28,500 Now",
             "Dear Taxpayer, You have an pending tax refund of INR 28,500. Enter your bank details, net banking password, and PAN number at http://incometax-refund-claim-portal.net/verify to process refund immediately."),
            ("Unrecognized Login Attempt Detected on NetBanking",
             "We blocked a login attempt from IP 185.220.101.5. If this was not you, secure your account now by updating your password and PIN at http://netbanking-security-update.com/login."),
            ("URGENT: Complete KYC Re-Verification Today",
             "As per RBI mandate, your account KYC has expired. Your account will be frozen tomorrow. Re-verify by uploading Aadhaar, PAN, and entering online password at http://rbi-kyc-update-online.com/auth."),
            ("Credit Card Limit Upgraded to INR 5,00,000 – Activate Now",
             "Congratulations! Your credit limit is upgraded to 5 Lakhs. To claim, enter your card details and OTP at http://credit-limit-upgrade-now.net/claim."),
            ("Security Breach Notice: Reset Your Password Instantly",
             "A security incident occurred on our servers. You must immediately reset your netbanking password at http://192.168.5.12/password-reset/bank.php or face permanent suspension."),
            ("Payment Declined – Update Billing Information",
             "Your recent payment of INR 14,500 was declined. Update your credit card details, CVV, and netbanking credentials at http://update-billing-info-secure.com/login."),
            ("Message from Branch Manager: Account Verification Required",
             "Dear Customer, I am your branch manager. Irregularities were detected on your account. Click http://branch-manager-verify.com and submit your login ID and password to resolve.")
        ]

        promo_spam = [
            ("100% Guaranteed Cash Reward Winner Notification!", "CONGRATULATIONS! You have won a guaranteed cash reward of $50,000! Click here http://claim-cash-prize-now.com to claim immediately! No risk!"),
            ("Claim Your Free iPhone 15 Pro Max Today!", "You were selected as today's lucky winner for a FREE iPhone 15 Pro! Fill out the survey and pay just $1 shipping at http://free-iphone-winner.net!"),
            ("Double Your Money in 24 Hours with AI Crypto Trading", "Guaranteed 200% returns daily! Deposit $500 and get $1,500 tomorrow. AI automated trading system. Join now at http://crypto-double-money.com!"),
            ("Weight Loss Miracle Pill - Lose 15kg in 2 Weeks!", "Doctors are amazed by this new natural weight loss supplement. No diet, no exercise needed! Order now at http://miracle-slim-pill.com for 80% discount!"),
            ("Cheap Pharmacy Online - No Prescription Required", "Buy generic Viagra, Cialis, Xanax online at 90% discount! Fast discreet worldwide delivery. Visit http://cheap-online-meds-discount.com!"),
            ("Pre-Approved Personal Loan of INR 10,00,000 at 0% Interest", "Get instant loan up to 10 Lakhs in 5 minutes! No document verification, no credit score check needed. Apply now at http://instant-easy-loan.net!"),
            ("Exclusive Rolex Watch Clearance Sale - 95% Off!", "Luxury Swiss watches starting at just $49! Authentic design, waterproof, lifetime warranty. Shop clearance sale at http://rolex-clearance-outlet.com!"),
            ("Earn $5,000/Week Working 1 Hour a Day from Home", "Legitimate work from home opportunity! No experience needed. Start making money today. Sign up at http://easy-home-income-system.com!"),
            ("You Have 1 Unread Private Message from Sarah", "Sarah sent you a private message and photo! Click http://dating-singles-chat-online.com to view her profile and chat now!"),
            ("Final Notice: Your Website Domain is About to Expire", "URGENT: Domain registration renewal required immediately. Click http://domain-renewal-service-alert.com to prevent domain deletion!")
        ]

        lottery_spam = [
            ("Mega Millions Jackpot Winner Notification - $1,50,00,000", "Official Notification: Your email address was selected in the International Email Lottery. Winnings: $15 Million USD. Contact claim agent at agent@lottery-winner.com!"),
            ("Toyota Motor Corporation Annual Car Sweepstakes Winner", "Congratulations! You won a brand new Toyota Fortuner + $100,000 cash in our annual lucky draw! Reply with your name and phone number to claim!"),
            ("UK National Lottery Official Prize Claim Department", "Your email won £2,500,000 in the UK National Lottery draw #9912. To release your funds, submit claim form at http://uk-lottery-claim-portal.com!"),
            ("Notification of Unclaimed Inheritance Funds - $8.5 Million", "Dear Friend, I am Barrister Mark Taylor. My late client left $8.5M with no beneficiary. Reply to claim funds as next of kin."),
            ("Coca-Cola 100th Anniversary Global Promo Winner", "You won $500,000 USD in the Coca-Cola Global Anniversary Promotion! Send your full name, address, and bank account number to claim@cocacola-promo.com!"),
            ("FIFA World Cup Lucky Fan Sweepstakes Winnings", "Congratulations! Ticket #99128 won $1,00,000 in FIFA Fan Sweepstakes. Claim your prize now at http://fifa-sweepstakes-winner.com!"),
            ("United Nations International Relief Fund Grant - $250,000", "The UN Relief Committee has selected you for a $250,000 grant. Send processing fee of $100 to receive wire transfer immediately."),
            ("Google Anniversary Email Draw - £750,000 Cash Prize", "Your email address won £750,000 in the Google Annual Sweepstakes. Reply with your passport copy and bank details to claim."),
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
