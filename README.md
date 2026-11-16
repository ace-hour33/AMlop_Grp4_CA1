# AIMLOPS CA1 - Group 4

## Deployment of MLFlow Tracking Server

Here is the process of deploying the MLFlow Tracking Server from Workshop 3 on Brightspace.
On AWS Academy Learner Lab:
1. Elastic Beanstalk > Create environment.
2. Application and environment name: `mlflow-aws-eb`.
3. Platform: Docker (running on 64bit Amazon Linux 2023).
4. Application code: Local file > `mlflow-eb.zip`.
5. Service access: service role `LabRole`, EC2 instance profile `LabInstanceProfile`, leaving EC2 key pair blank.
6. Infrastructure: single instance, instance type `t3.medium` only.
7. Create the environment.
