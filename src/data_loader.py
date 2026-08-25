"""
Data loading utilities for the Email Spam Detector project.
Uses pathlib for cross-platform file path resolution.
Includes hard-negative banking HAM and phishing SPAM augmentation examples
to teach the SBERT model the semantic difference between legitimate financial
notifications and phishing/scam emails.
"""

from pathlib import Path
import pandas as pd
from typing import Optional, List, Dict


def get_project_root() -> Path:
    """
    Find and return the root directory of the project.
    """
    current = Path(__file__).resolve().parent
    while current != current.parent:
        if (current / "data").exists() and (current / "notebooks").exists():
            return current
        current = current.parent
    return Path(__file__).resolve().parent.parent


def get_banking_hard_negatives() -> List[Dict[str, str]]:
    """
    Return realistic legitimate banking notification examples (HAM).
    These teach the SBERT model that financial terminology in the context
    of routine transaction confirmations is NOT spam.
    """
    return [
        # --- Salary Credit Notifications ---
        {"subject": "Salary Credit Notification – Month of August 2026",
         "body": "Dear Customer, Your monthly salary of INR 52,500 has been credited to your HDFC Bank savings account ending 4821 on August 24, 2026 via NEFT transaction SAL/2026/0824. Available Balance: INR 1,42,850.00. Thank you for banking with us. HDFC Bank Service Team",
         "label_name": "ham"},
        {"subject": "Salary Credited – INR 85,000",
         "body": "Dear Customer, Your salary of INR 85,000.00 has been credited to your account ending 7392 on 25-Aug-2026. Updated balance: INR 2,15,430.00. For details, please check your passbook or net banking. Regards, State Bank of India",
         "label_name": "ham"},
        {"subject": "Monthly Salary Credit – August 2026",
         "body": "Dear Customer, We are pleased to inform you that your monthly salary of INR 62,000 has been credited to your savings account ending 3456 on August 24, 2026. Available balance: INR 1,85,200.00. Thank you for banking with ICICI Bank.",
         "label_name": "ham"},
        {"subject": "Salary Credit Alert",
         "body": "Dear Account Holder, INR 45,000.00 has been credited to your account ending 9912 as salary payment on 25-Aug-2026 via NEFT Ref No. NEFT/2026/AUG/SAL001. Current Balance: INR 78,340.00. Axis Bank.",
         "label_name": "ham"},
        {"subject": "Salary Deposited to Your Account",
         "body": "Your salary of INR 72,500 has been deposited to your Kotak Mahindra Bank savings account on 24-Aug-2026. Transaction Reference: SAL20260824KMB. Available Balance: INR 1,12,800. For any queries, contact our customer service.",
         "label_name": "ham"},
        {"subject": "August 2026 Salary Credit Confirmation",
         "body": "Dear Customer, This is to confirm that your salary of INR 95,000 has been successfully credited to your Bank of Baroda savings account ending 5567 on 24-Aug-2026. Balance: INR 3,42,100. Thank you.",
         "label_name": "ham"},

        # --- Debit Transaction Notifications ---
        {"subject": "Debit Transaction Notification – INR 2,850",
         "body": "Dear Customer, An amount of INR 2,850 has been debited from your savings account ending 4821 on August 25, 2026. Transaction reference: TXN/2026/0825/DB001. Available Balance: INR 1,39,950.00. If this transaction was not authorized by you, please contact our helpline immediately. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "Debit Alert – INR 15,000",
         "body": "Dear Customer, INR 15,000.00 has been debited from your account ending 7392 on 25-Aug-2026 for NEFT transfer to Beneficiary Rajesh Kumar. Updated balance: INR 2,00,430.00. State Bank of India.",
         "label_name": "ham"},
        {"subject": "Transaction Alert: Debit of INR 3,500",
         "body": "An amount of INR 3,500 has been debited from your ICICI Bank account ending 3456 on 25-Aug-2026 towards online purchase at Amazon.in. Available balance: INR 1,81,700.00. ICICI Bank.",
         "label_name": "ham"},
        {"subject": "Debit Notification – INR 8,200",
         "body": "Dear Customer, A debit of INR 8,200 has been processed from your account ending 9912 on 25-Aug-2026. Transaction type: IMPS. Reference: IMPS/2026/0825/001. Balance: INR 70,140. Axis Bank.",
         "label_name": "ham"},
        {"subject": "Amount Debited from Your Account",
         "body": "INR 1,200.00 has been debited from your Kotak Mahindra Bank account ending 6634 on 25-Aug-2026 for mobile recharge. Available Balance: INR 45,600.00.",
         "label_name": "ham"},

        # --- ATM Cash Withdrawal Notifications ---
        {"subject": "ATM Cash Withdrawal Confirmation – INR 5,000",
         "body": "Dear Customer, Your ATM cash withdrawal of INR 5,000 was completed successfully at ATM ID ATM-9812 on August 25, 2026. Available balance: INR 48,250.00. If you did not perform this transaction, please call our 24x7 helpline. State Bank of India.",
         "label_name": "ham"},
        {"subject": "ATM Withdrawal Alert – INR 10,000",
         "body": "Dear Customer, INR 10,000 has been withdrawn from your HDFC Bank account ending 4821 at ATM ID HDFC-ATM-4523 on 25-Aug-2026. Available Balance: INR 1,29,950. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "ATM Cash Withdrawal – INR 2,000",
         "body": "An ATM cash withdrawal of INR 2,000 was processed from your ICICI Bank account ending 3456 at ATM location Sector 62, Noida on 25-Aug-2026. Balance: INR 1,79,700. ICICI Bank.",
         "label_name": "ham"},
        {"subject": "ATM Withdrawal Notification",
         "body": "Dear Customer, INR 20,000 has been withdrawn from your account ending 9912 via ATM on 25-Aug-2026. Transaction Reference: ATM/2026/0825/W001. Available balance: INR 50,140. Axis Bank.",
         "label_name": "ham"},
        {"subject": "ATM Transaction Completed – INR 3,000",
         "body": "Your ATM withdrawal of INR 3,000 at ATM ID KMB-1234 has been processed successfully on 25-Aug-2026. Account ending 6634. Balance: INR 42,600. Kotak Mahindra Bank.",
         "label_name": "ham"},

        # --- UPI Payment Notifications ---
        {"subject": "UPI Payment Successful – INR 1,250",
         "body": "Your UPI payment of INR 1,250 was successfully completed on August 25, 2026. Transaction ID: UPI/2026/0825/T001. Paid to: Swiggy. You can view the complete transaction details in your official banking application. Regards, Digital Banking Team.",
         "label_name": "ham"},
        {"subject": "UPI Transaction Alert – INR 500",
         "body": "Dear Customer, INR 500.00 has been debited from your account ending 4821 via UPI payment to PhonePe Merchant on 25-Aug-2026. UPI Ref: 226825001234. Balance: INR 1,38,700. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "UPI Payment Confirmation – INR 2,100",
         "body": "Your UPI payment of INR 2,100 to Zomato has been completed on 25-Aug-2026. Transaction Reference: UPI/2026/0825/ZOM001. Account ending 7392. Updated balance: INR 1,98,330. State Bank of India.",
         "label_name": "ham"},
        {"subject": "UPI Transfer Successful",
         "body": "INR 10,000.00 has been transferred via UPI from your ICICI Bank account ending 3456 to ICICI Bank account holder Mr. Amit Sharma on 25-Aug-2026. UPI Reference: 226825005678. Balance: INR 1,69,700. ICICI Bank.",
         "label_name": "ham"},
        {"subject": "UPI Payment – INR 350",
         "body": "Dear Customer, Your UPI payment of INR 350 to Paytm Merchant was successful on 25-Aug-2026. Transaction ID: UPI/2026/0825/PTM001. Balance: INR 69,790. Axis Bank.",
         "label_name": "ham"},
        {"subject": "UPI Received – INR 5,000",
         "body": "Dear Customer, INR 5,000.00 has been credited to your account ending 6634 via UPI from Mr. Vikram Singh on 25-Aug-2026. UPI Ref: 226825009012. Updated Balance: INR 47,600. Kotak Mahindra Bank.",
         "label_name": "ham"},

        # --- Fixed Deposit Maturity Notifications ---
        {"subject": "Fixed Deposit Maturity Notification",
         "body": "Dear Customer, Your Fixed Deposit of INR 2,00,000 (FD No. FD/2024/HDFC/7891) has matured on August 25, 2026. The maturity amount of INR 2,34,500 including interest has been credited to your savings account ending 4821. Thank you for investing with HDFC Bank.",
         "label_name": "ham"},
        {"subject": "FD Maturity Alert – INR 5,00,000",
         "body": "Dear Customer, Your Fixed Deposit bearing account number FD-2024-SBI-4567 for INR 5,00,000 has matured on 25-Aug-2026. Maturity proceeds of INR 5,87,500 have been credited to your savings account ending 7392. State Bank of India.",
         "label_name": "ham"},
        {"subject": "Fixed Deposit Maturity Reminder",
         "body": "Dear Customer, This is to inform you that your Fixed Deposit of INR 1,00,000 (FD Ref: ICICI/FD/2024/3210) is maturing on 30-Aug-2026. Please visit your nearest branch or use net banking to renew or withdraw. ICICI Bank.",
         "label_name": "ham"},
        {"subject": "FD Auto-Renewal Confirmation",
         "body": "Dear Customer, Your Fixed Deposit of INR 3,00,000 (FD No. AXIS/FD/2024/8901) that matured on 25-Aug-2026 has been auto-renewed for 12 months at 7.25% p.a. interest rate. Maturity date: 25-Aug-2027. Axis Bank.",
         "label_name": "ham"},

        # --- Loan EMI Reminders ---
        {"subject": "Loan EMI Reminder – Due on 01-Sep-2026",
         "body": "Dear Customer, This is a reminder that your Home Loan EMI of INR 28,500 (Loan Account: HL/2022/HDFC/5678) is due on 01-Sep-2026. Please ensure sufficient balance in your account ending 4821 for auto-debit. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "EMI Deduction Successful – INR 15,200",
         "body": "Dear Customer, Your Car Loan EMI of INR 15,200 for Loan Account CL/2023/SBI/9012 has been successfully deducted from your savings account ending 7392 on 25-Aug-2026. Next EMI due: 25-Sep-2026. State Bank of India.",
         "label_name": "ham"},
        {"subject": "Personal Loan EMI Payment Confirmation",
         "body": "Dear Customer, We confirm that your Personal Loan EMI of INR 12,000 (Loan No. PL/2024/ICICI/6789) has been debited from your account ending 3456 on 25-Aug-2026. Outstanding principal: INR 2,85,000. ICICI Bank.",
         "label_name": "ham"},
        {"subject": "EMI Due Notification",
         "body": "Dear Customer, Your Education Loan EMI of INR 8,500 is due on 01-Sep-2026. Loan Account: EL/2023/AXIS/3456. Please maintain sufficient funds in your linked account. Axis Bank.",
         "label_name": "ham"},

        # --- Bank Statement Notifications ---
        {"subject": "Your Monthly Bank Statement – August 2026",
         "body": "Dear Customer, Your monthly account statement for the period 01-Aug-2026 to 25-Aug-2026 for account ending 4821 is now available. You can download it from net banking or mobile banking. Opening Balance: INR 95,000. Closing Balance: INR 1,39,950. Total Credits: INR 85,000. Total Debits: INR 40,050. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "Account Statement Ready for Download",
         "body": "Dear Customer, Your SBI savings account statement for August 2026 is ready. Account ending 7392. You can access it through SBI YONO app or internet banking. State Bank of India.",
         "label_name": "ham"},
        {"subject": "E-Statement Available – August 2026",
         "body": "Dear Customer, Your e-statement for ICICI Bank account ending 3456 for the month of August 2026 is now available for viewing on iMobile app and internet banking. ICICI Bank.",
         "label_name": "ham"},

        # --- Interest Credit Notifications ---
        {"subject": "Interest Credit Notification – Savings Account",
         "body": "Dear Customer, Interest of INR 1,250.00 has been credited to your savings account ending 4821 for the quarter ending June 2026 at the rate of 3.50% per annum. Updated Balance: INR 1,41,100. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "Quarterly Interest Credited",
         "body": "Dear Customer, Quarterly interest of INR 2,100.00 has been credited to your SBI savings account ending 7392 for Q1 FY 2026-27. Interest Rate: 2.70% p.a. Balance after interest: INR 2,17,530. State Bank of India.",
         "label_name": "ham"},
        {"subject": "Interest Payment – Fixed Deposit",
         "body": "Dear Customer, Interest of INR 8,750 on your Fixed Deposit FD/2024/AXIS/8901 has been credited to your savings account ending 9912 on 25-Aug-2026. Axis Bank.",
         "label_name": "ham"},

        # --- Card Transaction Notifications ---
        {"subject": "Credit Card Transaction Alert – INR 4,500",
         "body": "Dear Customer, Your HDFC Bank Credit Card ending 8834 has been charged INR 4,500 at Flipkart on 25-Aug-2026. If you did not make this transaction, please contact us immediately. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "Debit Card Transaction – INR 1,800",
         "body": "Dear Customer, Your SBI Debit Card ending 5521 was used for a POS transaction of INR 1,800 at Big Bazaar, Delhi on 25-Aug-2026. Available Balance: INR 2,13,630. State Bank of India.",
         "label_name": "ham"},
        {"subject": "Card Transaction Notification",
         "body": "Your ICICI Bank credit card ending 7723 has been used for an online transaction of INR 6,299 at Amazon.in on 25-Aug-2026. Available credit limit: INR 1,43,701. ICICI Bank.",
         "label_name": "ham"},
        {"subject": "Credit Card Bill Payment Confirmation",
         "body": "Dear Customer, Your credit card bill payment of INR 12,500 for card ending 8834 has been received on 25-Aug-2026. Thank you for your timely payment. Outstanding balance: INR 0. HDFC Bank.",
         "label_name": "ham"},

        # --- Account Balance Notifications ---
        {"subject": "Account Balance Update",
         "body": "Dear Customer, Your savings account ending 4821 has a current balance of INR 1,39,950.00 as of 25-Aug-2026, 6:00 PM. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "Daily Balance Alert",
         "body": "Dear Customer, Account ending 7392. Balance as on 25-Aug-2026: INR 2,00,430.00. State Bank of India.",
         "label_name": "ham"},
        {"subject": "Minimum Balance Alert",
         "body": "Dear Customer, Your savings account ending 3456 balance is INR 8,500 which is below the minimum average quarterly balance of INR 10,000. Please maintain sufficient balance to avoid charges. ICICI Bank.",
         "label_name": "ham"},

        # --- Insurance / Investment Notifications ---
        {"subject": "SIP Installment Deducted – INR 5,000",
         "body": "Dear Investor, Your SIP installment of INR 5,000 for HDFC Mid-Cap Opportunities Fund has been debited from your account ending 4821 on 25-Aug-2026. Units allotted: 23.45 at NAV 213.22. HDFC Mutual Fund.",
         "label_name": "ham"},
        {"subject": "Insurance Premium Deducted",
         "body": "Dear Customer, Your annual life insurance premium of INR 18,000 for Policy No. LI/2023/HDFC/9876 has been debited from your account ending 4821 on 25-Aug-2026. Policy status: Active. HDFC Life Insurance.",
         "label_name": "ham"},

        # --- NEFT/RTGS Transfer Notifications ---
        {"subject": "NEFT Transfer Successful – INR 25,000",
         "body": "Dear Customer, Your NEFT transfer of INR 25,000 to beneficiary Mr. Suresh Patel (Account: XXXX1234, ICICI Bank) has been completed on 25-Aug-2026. NEFT Reference: NEFTN2026082500123. Balance: INR 1,14,950. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "RTGS Transfer Confirmation – INR 2,00,000",
         "body": "Dear Customer, RTGS transfer of INR 2,00,000 from your account ending 7392 to beneficiary M/s ABC Traders has been processed on 25-Aug-2026. RTGS UTR: SBIN226082500089. Updated Balance: INR 15,430. State Bank of India.",
         "label_name": "ham"},
        {"subject": "Fund Transfer Successful",
         "body": "Dear Customer, INR 50,000 has been transferred from your ICICI Bank account ending 3456 via IMPS to account holder Mrs. Priya Singh on 25-Aug-2026. IMPS Ref: 226825012345. Balance: INR 1,19,700. ICICI Bank.",
         "label_name": "ham"},

        # --- Cheque / DD Related ---
        {"subject": "Cheque Deposited – INR 30,000",
         "body": "Dear Customer, A cheque of INR 30,000 (Cheque No. 456789) has been deposited to your account ending 4821 on 25-Aug-2026. The amount will be credited subject to clearance. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "Cheque Cleared – INR 30,000",
         "body": "Dear Customer, Cheque No. 456789 for INR 30,000 deposited on 25-Aug-2026 has been cleared and credited to your account ending 4821. Updated Balance: INR 1,69,950. HDFC Bank.",
         "label_name": "ham"},

        # --- Tax Related Banking ---
        {"subject": "TDS Deducted on Fixed Deposit Interest",
         "body": "Dear Customer, TDS of INR 875 has been deducted on interest earned on your Fixed Deposit FD/2024/HDFC/7891 for FY 2026-27. Net interest credited: INR 7,875. Please collect Form 16A from your branch. HDFC Bank.",
         "label_name": "ham"},

        # --- KYC / Document Update (Legitimate) ---
        {"subject": "KYC Documents Updated Successfully",
         "body": "Dear Customer, Your KYC documents have been successfully updated for account ending 4821. Your account is now fully KYC compliant. No further action is required from your end. Thank you. HDFC Bank.",
         "label_name": "ham"},

        # --- Reward Points (Legitimate) ---
        {"subject": "Reward Points Statement – August 2026",
         "body": "Dear Customer, Your HDFC Bank credit card ending 8834 reward points summary for August 2026: Points earned this month: 450. Total available points: 12,350. You can redeem your points through SmartBuy or net banking. HDFC Bank.",
         "label_name": "ham"},

        # --- Additional diverse banking notifications ---
        {"subject": "New Beneficiary Added Successfully",
         "body": "Dear Customer, A new beneficiary Mr. Rahul Mehta (ICICI Bank, Account ending 5678) has been added to your HDFC Bank net banking on 25-Aug-2026. If you did not authorize this, please contact us. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "Mobile Banking Registration Confirmation",
         "body": "Dear Customer, Your mobile number 98XXXXXX45 has been successfully registered for SBI YONO mobile banking on 25-Aug-2026. State Bank of India.",
         "label_name": "ham"},
        {"subject": "Standing Instruction Executed – Rent Payment INR 18,000",
         "body": "Dear Customer, Standing instruction for rent payment of INR 18,000 to Mr. Anil Gupta has been executed on 25-Aug-2026 from your account ending 4821. Balance: INR 1,21,950. HDFC Bank.",
         "label_name": "ham"},
        {"subject": "Demand Draft Issued – INR 50,000",
         "body": "Dear Customer, Demand Draft No. DD/2026/HDFC/12345 for INR 50,000 has been issued from your account ending 4821 in favour of XYZ University on 25-Aug-2026. Charges: INR 150. Balance: INR 1,21,800. HDFC Bank.",
         "label_name": "ham"},
    ]


def get_phishing_hard_negatives() -> List[Dict[str, str]]:
    """
    Return realistic phishing/scam email examples (SPAM).
    These teach the SBERT model that financial terminology combined with
    credential requests, urgency threats, and suspicious URLs IS spam.
    """
    return [
        # --- Account Suspension / Verification Phishing ---
        {"subject": "URGENT: Your Bank Account Will Be Terminated in 24 Hours",
         "body": "Dear Account Holder, We detected suspicious unauthorized attempts on your bank account. Your account has been temporarily locked. To prevent permanent cancellation, you must verify your identity immediately by clicking the secure link below: http://192.168.1.105/bank-verification-login/auth.php Enter your account number, online banking password, and ATM PIN to restore access. Failure to verify within 24 hours will result in legal action and account freezing.",
         "label_name": "spam"},
        {"subject": "Account Suspended – Immediate Verification Required",
         "body": "Dear Customer, Your bank account has been suspended due to unusual activity. To restore access, please verify your identity by providing your account number, password, and registered mobile OTP at the link below. http://secure-bank-verify.com/restore Failure to verify within 12 hours will result in permanent account closure.",
         "label_name": "spam"},
        {"subject": "Your Account Has Been Locked – Take Action Now",
         "body": "Dear Valued Customer, We have detected unrecognized login attempts on your online banking account. For your security, we have temporarily locked your account. To unlock it, click here: http://45.33.12.98/secure-login.php You must enter your User ID, Password, and ATM PIN. This is mandatory to continue using your account.",
         "label_name": "spam"},
        {"subject": "Security Alert: Unauthorized Access Detected",
         "body": "Dear Customer, An unauthorized attempt to access your account was detected from an unknown IP address. Your account will be permanently suspended unless you confirm your identity within 6 hours. Click the link to verify: http://bank-security-update.net/verify.html Enter your net banking credentials and card details to restore access immediately.",
         "label_name": "spam"},
        {"subject": "Important: Verify Your Bank Account Details",
         "body": "Dear Customer, As part of our annual security review, we need you to verify your bank account information. Please click the link below and enter your account number, password, date of birth, and PAN number. http://verify-bankinfo-secure.com/auth Failure to complete verification will result in account deactivation.",
         "label_name": "spam"},

        # --- Card / PIN Phishing ---
        {"subject": "Your Card Has Been Blocked – Reactivate Now",
         "body": "Dear Card Holder, Your debit card ending 5521 has been blocked due to suspicious activity. To reactivate your card, please enter your card number, CVV, expiry date, and ATM PIN at the link below. http://card-reactivation-portal.com/unblock.php Act immediately to avoid permanent card cancellation.",
         "label_name": "spam"},
        {"subject": "ATM Card Reactivation Required",
         "body": "Dear Customer, Your ATM card has been temporarily deactivated for security reasons. To reactivate it, submit your card number, PIN, and OTP by clicking: http://192.168.2.45/card-activation This must be completed within 24 hours or your card will be permanently disabled.",
         "label_name": "spam"},
        {"subject": "Credit Card Limit Upgrade – Confirm Details",
         "body": "Congratulations! Your credit card limit has been pre-approved for an upgrade to INR 5,00,000. To activate your new limit, please confirm your card details including card number, CVV, expiry, and PIN at http://credit-upgrade-now.net/confirm This offer expires in 48 hours!",
         "label_name": "spam"},

        # --- OTP / Password Phishing ---
        {"subject": "OTP Verification Required for Your Account",
         "body": "Dear Customer, We need to verify your account with a one-time password. Please share the OTP sent to your registered mobile number by replying to this email along with your account number and net banking password. This is required for security compliance. Failure to respond will result in account suspension.",
         "label_name": "spam"},
        {"subject": "Password Reset Required – Immediate Action",
         "body": "Dear User, Your net banking password has expired. To reset your password, click the link below and enter your current password, new password, and the OTP sent to your phone. http://reset-password-secure.com/banking If you do not reset within 24 hours, your account will be locked.",
         "label_name": "spam"},
        {"subject": "Confirm Your Login Credentials",
         "body": "Dear Customer, As part of our new security protocol, please confirm your online banking credentials by clicking the link below. You will need to enter your username, password, and answer your security questions. http://confirm-banking-login.net/secure Failure to confirm will result in restricted account access.",
         "label_name": "spam"},

        # --- Tax Refund / Reward Scams ---
        {"subject": "Income Tax Refund – INR 28,500 Pending",
         "body": "Dear Taxpayer, You have an unclaimed income tax refund of INR 28,500 for Assessment Year 2025-26. To claim your refund, please submit your bank account details, PAN number, and Aadhaar number at the link below. http://incometax-refund-claim.com/verify Refund will be processed within 3 business days.",
         "label_name": "spam"},
        {"subject": "Claim Your Reward – INR 1,00,000 Cash Prize",
         "body": "CONGRATULATIONS! You have been selected as the winner of INR 1,00,000 in our annual customer loyalty program. To claim your prize, submit your bank account number, IFSC code, and a copy of your PAN card at claim-reward-now.com/winner Act now – this offer expires in 24 hours!",
         "label_name": "spam"},
        {"subject": "You've Won a Free iPhone 15 Pro!",
         "body": "Dear Customer, You have been randomly selected to receive a free iPhone 15 Pro as part of our promotional campaign! To claim your prize, click the link below and provide your shipping address and credit card details for verification. http://free-iphone-winners.com/claim Limited time offer – expires today!",
         "label_name": "spam"},

        # --- Loan / Insurance Scams ---
        {"subject": "Pre-Approved Personal Loan – No Documentation Required",
         "body": "Dear Customer, You have been pre-approved for a personal loan of INR 10,00,000 at 0% interest! No documentation or credit check required. To avail this exclusive offer, share your PAN number, Aadhaar number, and bank account details. SMS LOAN to 56789 or click http://instant-loan-approval.com/apply Offer valid for 24 hours only!",
         "label_name": "spam"},
        {"subject": "Insurance Claim Settlement – Action Required",
         "body": "Dear Policyholder, Your insurance claim of INR 5,00,000 has been approved. To receive the settlement amount, please provide your policy number, bank account details, and identity proof at http://insurance-claim-settle.com/verify Processing will begin immediately upon verification.",
         "label_name": "spam"},

        # --- KYC Phishing ---
        {"subject": "URGENT: Complete KYC or Account Will Be Frozen",
         "body": "Dear Customer, As per RBI guidelines, your account KYC is incomplete. Your account will be frozen within 48 hours if KYC is not updated. Click the link below to update your KYC: http://update-kyc-now.com/verify Upload your Aadhaar, PAN, and enter your account password to complete the process. This is mandatory and cannot be extended.",
         "label_name": "spam"},
        {"subject": "Re-KYC Verification – Last Reminder",
         "body": "Dear Customer, This is the final reminder to complete your Re-KYC verification. Your account services will be suspended on 01-Sep-2026 if not completed. Submit your documents at http://rekyc-verification.net/upload along with your net banking credentials for identity confirmation.",
         "label_name": "spam"},

        # --- Generic Phishing with Financial Language ---
        {"subject": "Confirm Your Bank Transfer of INR 50,000",
         "body": "Dear Customer, A transfer of INR 50,000 was initiated from your account. If you did not authorize this transaction, click the link below immediately to cancel and secure your account: http://192.168.5.22/cancel-transfer.php You must enter your account number, password, and OTP to cancel this transfer.",
         "label_name": "spam"},
        {"subject": "Payment Declined – Update Your Information",
         "body": "Dear Customer, Your recent payment of INR 12,000 was declined due to outdated account information. To update your details and prevent further payment failures, click here: http://update-payment-info.com/secure Enter your card number, CVV, and PIN to update your records.",
         "label_name": "spam"},
        {"subject": "Suspicious Transaction Alert – Verify Now",
         "body": "Dear Customer, A suspicious transaction of INR 45,000 was attempted from your account. To block this transaction and secure your account, click: http://block-transaction-secure.com/verify You must confirm your identity by entering your net banking password and OTP within the next 30 minutes.",
         "label_name": "spam"},

        # --- Impersonation / Social Engineering ---
        {"subject": "Message from Your Bank Manager – Urgent",
         "body": "Dear Customer, I am your new relationship manager at the bank. I noticed some irregularities with your account and need to verify your details urgently. Please reply with your account number, registered mobile number, and net banking password so I can resolve this immediately. Regards, Ravi Kumar, Relationship Manager.",
         "label_name": "spam"},
        {"subject": "RBI Compliance – Mandatory Account Update",
         "body": "Dear Account Holder, As per RBI Circular No. RBI/2026-27/45 dated 15-Aug-2026, all bank account holders must re-verify their accounts. Submit your Aadhaar number, PAN card, bank account details, and net banking password at http://rbi-compliance-update.com/verify Failure to comply within 72 hours will result in account deactivation as per RBI mandate.",
         "label_name": "spam"},

        # --- Cryptocurrency / Investment Scams ---
        {"subject": "Double Your Money in 7 Days – Guaranteed Returns",
         "body": "EXCLUSIVE INVESTMENT OPPORTUNITY! Invest INR 50,000 and get INR 1,00,000 guaranteed within 7 days. Our AI-powered trading system has a 99.9% success rate. Transfer funds to the account below to get started. Contact us for bank details and registration at invest-now-profit.com No risk, 100% money-back guarantee!",
         "label_name": "spam"},
        {"subject": "Free Bitcoin Worth INR 25,000 – Claim Now",
         "body": "Dear User, You've been selected to receive free Bitcoin worth INR 25,000! To claim, create your wallet at http://free-bitcoin-claim.net/register and provide your bank account details for KYC verification. Offer valid for first 100 claimants only!",
         "label_name": "spam"},

        # --- Job / Employment Scams with Financial Angle ---
        {"subject": "Work From Home – Earn INR 50,000 Daily",
         "body": "AMAZING OPPORTUNITY! Earn INR 50,000 per day working from home. No experience required. Just invest INR 5,000 as registration fee and start earning immediately. Transfer registration fee to our bank account and receive your login credentials. Contact: earn-from-home-now@gmail.com",
         "label_name": "spam"},

        # --- More phishing patterns ---
        {"subject": "Your Account Will Be Suspended Unless You Verify",
         "body": "Dear Customer, Due to recent security concerns, your account will be permanently suspended within 24 hours unless you verify your identity immediately. Click the secure verification link below to confirm your account details and prevent suspension: http://account-verify-secure.com/login Enter your user ID, password, and mobile OTP.",
         "label_name": "spam"},
        {"subject": "Update Your Payment Method to Avoid Service Disruption",
         "body": "Dear Customer, Your payment method on file has expired. To avoid disruption of banking services, please update your payment method by entering your new card number, CVV, expiry date, and billing address at http://update-payment-now.com/billing This must be completed within 48 hours.",
         "label_name": "spam"},
    ]


def load_clean_data(data_path: Path = None) -> pd.DataFrame:
    """
    Load the cleaned email dataset and augment with hard-negative examples.

    Args:
        data_path: Optional path to emails_clean.csv. If None, uses default location.

    Returns:
        pd.DataFrame containing augmented email records.
    """
    if data_path is None:
        data_path = get_project_root() / "data" / "processed" / "emails_clean.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    # Ensure missing strings in body or subject are handled
    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")
    df["model_text"] = df["model_text"].fillna(df["subject"] + " " + df["body"])

    # Augment with hard-negative banking HAM and phishing SPAM examples
    banking_hams = get_banking_hard_negatives()
    phishing_spams = get_phishing_hard_negatives()

    augment_rows = []
    for example in banking_hams + phishing_spams:
        augment_rows.append({
            "subject": example["subject"],
            "body": example["body"],
            "label_name": example["label_name"],
            "label": 0 if example["label_name"] == "ham" else 1,
            "model_text": f"{example['subject']} {example['body']}",
            "sender": "",
            "recipient": "",
            "date": "",
            "html_content": "",
            "has_html": 0,
            "attachment_count": 0,
            "url_count": 0,
            "source_folder": "hard_negative_augmentation",
            "filename": "",
            "duplicate_key": "",
            "subject_length": len(example["subject"]),
            "body_length": len(example["body"]),
            "html_length": 0,
            "word_count": len(f"{example['subject']} {example['body']}".split()),
            "digit_count": sum(c.isdigit() for c in f"{example['subject']} {example['body']}"),
            "exclamation_count": f"{example['subject']} {example['body']}".count("!"),
            "source": "hard_negative_augmentation"
        })

    augment_df = pd.DataFrame(augment_rows)
    df = pd.concat([df, augment_df], ignore_index=True)

    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")
    df["model_text"] = df["model_text"].fillna(df["subject"] + " " + df["body"])

    return df
