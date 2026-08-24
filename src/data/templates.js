export const CATEGORIES = [
  'billing',
  'account_access',
  'technical_issue',
  'security',
  'feature_request',
  'cancellation',
  'general_question',
];

export const PRIORITIES = ['low', 'medium', 'high', 'critical'];

export const CUSTOMER_TIERS = ['free', 'pro', 'business'];
export const PRODUCTS = ['dashboard', 'api', 'mobile', 'integrations', 'workspace', 'billing', 'security'];

export const TEMPLATE_LIBRARY = {
  billing: {
    train: [
      ['I was charged twice', 'Two identical {amount} charges appeared for my {product} subscription.'],
      ['Invoice amount is incorrect', 'My latest invoice shows {amount}, but the plan price should be lower.'],
      ['Refund has not arrived', 'The refund approved {time} ago is still missing from my card statement.'],
      ['Payment failed but money left my account', 'The checkout said payment failed, yet {amount} was deducted.'],
      ['Need a copy of my invoice', 'Please send the invoice for the latest {product} renewal.'],
      ['Unexpected subscription renewal', 'My plan renewed automatically and I do not recognize the {amount} charge.'],
    ],
    validation: [
      ['Duplicate card payment', 'The same purchase is listed twice on my bank statement.'],
      ['Wrong tax on invoice', 'The tax value in the invoice does not match our company details.'],
      ['Refund pending', 'The refund status says completed, but the money has not returned.'],
    ],
    test: [
      ['The payment appears two times', 'I can see a pair of matching debits for one subscription renewal.'],
      ['My statement does not match the plan', 'The amount collected is different from the advertised subscription price.'],
      ['Reimbursement still absent', 'Support confirmed a reimbursement, although my balance has not changed.'],
      ['Charged after trial ended', 'The trial converted into a paid plan without the expected reminder.'],
    ],
  },
  account_access: {
    train: [
      ['I cannot log in', 'My password is accepted nowhere and I cannot access the {product}.'],
      ['Account locked after failed attempts', 'The sign-in page says my account is locked.'],
      ['Password reset email never arrives', 'I requested a reset link several times but received nothing.'],
      ['Two-factor code is not working', 'The authentication code from my {device} is rejected.'],
      ['Lost access to old email', 'I need to change the email address before I can sign in.'],
      ['Workspace invitation expired', 'The invite link for our company workspace no longer works.'],
    ],
    validation: [
      ['Sign-in loop', 'After entering my credentials I am returned to the login page.'],
      ['Reset link missing', 'No password recovery message is reaching my inbox.'],
      ['Authenticator unavailable', 'I replaced my phone and no longer have the authentication codes.'],
    ],
    test: [
      ['The portal keeps rejecting me', 'Valid credentials return me to the authentication screen every time.'],
      ['Recovery message never showed up', 'I checked spam and still cannot find the account recovery email.'],
      ['Old phone held my access codes', 'My previous handset is gone and I cannot complete verification.'],
      ['Invitation cannot be redeemed', 'The team access link reports that it is no longer valid.'],
    ],
  },
  technical_issue: {
    train: [
      ['API returns {error}', 'Requests to the {product} endpoint started failing {time} ago.'],
      ['Dashboard will not load', 'The screen stays blank after login and the browser console shows {error}.'],
      ['Mobile app crashes', 'The app closes whenever I open the {feature} screen.'],
      ['Integration stopped syncing', 'New records are not reaching the connected {product} system.'],
      ['Production service is down', 'All users receive errors and our workflow is blocked.'],
      ['Export is stuck', 'The CSV export remains at zero percent for more than an hour.'],
    ],
    validation: [
      ['Requests time out', 'Every API call exceeds the timeout and our jobs are backing up.'],
      ['Blank application page', 'The application renders an empty view after authentication.'],
      ['Synchronization delay', 'Updates are no longer copied to the external integration.'],
    ],
    test: [
      ['The endpoint is responding too slowly', 'Calls that used to finish quickly now expire before a response arrives.'],
      ['Nothing renders after sign-in', 'Only a white page appears, although authentication succeeds.'],
      ['Data stopped flowing between systems', 'Recent changes never reach the connected platform.'],
      ['Every user is blocked by an outage', 'Our production team cannot use the service at all.'],
    ],
  },
  security: {
    train: [
      ['Unknown login detected', 'I received an alert for a sign-in from a {device} I do not own.'],
      ['My account may be hacked', 'Settings changed without my permission and I see unfamiliar activity.'],
      ['Unauthorized transaction', 'A transfer of {amount} was created by someone else.'],
      ['API key exposed', 'A secret key was committed to a public repository and must be revoked.'],
      ['Suspicious password change', 'The password was changed even though I did not request it.'],
      ['Stolen device has active session', 'My {device} was stolen and the application is still logged in.'],
    ],
    validation: [
      ['Unrecognized session', 'The active sessions page lists a location that is not mine.'],
      ['Credential leak', 'Our access token may have appeared in public logs.'],
      ['Account takeover concern', 'Profile and recovery settings were modified by an unknown person.'],
    ],
    test: [
      ['Someone else is using my profile', 'I found activity and settings changes that I never performed.'],
      ['A secret is publicly visible', 'A production credential was accidentally published and needs immediate rotation.'],
      ['Foreign session must be terminated', 'The account shows an active device from a place I have never visited.'],
      ['Money moved without authorization', 'A transfer appears in the account although nobody on our team created it.'],
    ],
  },
  feature_request: {
    train: [
      ['Please add {feature}', 'Our team would benefit from {feature} in the {product}.'],
      ['Dark mode request', 'Could you add a dark theme to reduce eye strain?'],
      ['Need bulk editing', 'Editing records one at a time is slowing down our workflow.'],
      ['Add another export format', 'We need to export reports as PDF in addition to CSV.'],
      ['Support custom webhooks', 'Please allow configurable webhook headers and retry policies.'],
      ['Add role templates', 'Reusable permission templates would simplify onboarding.'],
    ],
    validation: [
      ['Suggestion for the roadmap', 'A calendar view would make planning much easier.'],
      ['Request for batch actions', 'Please let users update many records in one operation.'],
      ['New integration idea', 'It would be useful to connect directly to another platform.'],
    ],
    test: [
      ['It would be useful to have this capability', 'A comparison view between two reports would improve our process.'],
      ['Can the product support mass changes?', 'We need one action that updates a selected group of records.'],
      ['Please consider this enhancement', 'Saving reusable filters would remove repetitive work for our team.'],
      ['A connector is missing', 'Direct synchronization with our planning tool would be valuable.'],
    ],
  },
  cancellation: {
    train: [
      ['Cancel my subscription', 'Please stop the {product} plan before the next renewal.'],
      ['Close our account', 'We are leaving the service and need all billing to end.'],
      ['Downgrade to free plan', 'The paid features are no longer required by our team.'],
      ['End trial immediately', 'Please cancel the trial so it cannot convert into a paid plan.'],
      ['Remove the extra seat', 'We need to reduce the number of paid users this month.'],
      ['Delete account and data', 'Please close the account and explain the data deletion process.'],
    ],
    validation: [
      ['Stop future renewals', 'I do not want another subscription charge next month.'],
      ['Terminate company plan', 'Our organization is moving to another provider.'],
      ['Reduce paid licenses', 'Several employees left and we need fewer seats.'],
    ],
    test: [
      ['Do not bill us again', 'Please ensure the current term is the last paid period.'],
      ['We are discontinuing the service', 'Our team has selected a different platform and wants the account closed.'],
      ['Lower the number of licensed users', 'Only a smaller group will continue using the product.'],
      ['Erase the workspace after closure', 'Explain how to terminate service and remove retained information.'],
    ],
  },
  general_question: {
    train: [
      ['How does {feature} work?', 'I would like an explanation of this feature before enabling it.'],
      ['Where can I find the documentation?', 'Please point me to the guide for the {product}.'],
      ['What plans are available?', 'I am comparing the limits and prices of each subscription tier.'],
      ['Is there a service status page?', 'Where can I check scheduled maintenance and incidents?'],
      ['Does the product support my region?', 'I need information about availability and data residency.'],
      ['How do I invite a teammate?', 'What steps are required to add another user to the workspace?'],
    ],
    validation: [
      ['Need product information', 'Can you explain the difference between the available plans?'],
      ['Looking for a guide', 'Where is the setup documentation for the integration?'],
      ['Question about availability', 'Is this capability offered in every country?'],
    ],
    test: [
      ['I need clarification before using the product', 'Please explain what this option changes and whether it has extra cost.'],
      ['Where are the setup instructions?', 'I am looking for a step-by-step guide to configure the connection.'],
      ['Which subscription should we choose?', 'What are the practical differences among the plan levels?'],
      ['Can our team use this in another location?', 'I need to understand regional availability and hosting choices.'],
    ],
  },
};

export const FEATURES = [
  'dark mode',
  'scheduled reports',
  'audit logs',
  'single sign-on',
  'advanced filters',
  'custom dashboards',
  'data retention controls',
];

export const DEVICES = ['phone', 'laptop', 'tablet', 'browser', 'workstation'];
export const ERRORS = ['500', '502', 'timeout', 'connection refused', 'invalid response'];
export const TIMES = ['ten minutes', 'one hour', 'two days', 'since yesterday', 'this morning'];
