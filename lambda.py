import json
import boto3
import base64

s3 = boto3.client('s3')

def lambda_handler(event, context):
    """A function to serialize target data from S3"""

    # Get the s3 address from the Step Function event input
    key = event["s3_key"] 
    bucket = event["s3_bucket"]  

    # Download the data from s3 to /tmp/image.png
    s3.download_file(bucket, key, "/tmp/image.png") 

    # We read the data from a file
    with open("/tmp/image.png", "rb") as f:
        image_data = base64.b64encode(f.read())

    # Pass the data back to the Step Function
    print("Event:", event.keys())
    return {
        'statusCode': 200,
        'body': {
            "image_data": image_data.decode("utf-8"),  # decode for JSON serialization
            "s3_bucket": bucket,
            "s3_key": key,
            "inferences": []
        }
    }




import json
import boto3
import base64

# Fill this in with the name of your deployed model
ENDPOINT = "image-classification-2025-09-18-23-19-54-711"  

# Create SageMaker runtime client
sagemaker_runtime = boto3.client("sagemaker-runtime")

def lambda_handler(event, context):
    # Decode the image data from the event
    image = base64.b64decode(event["body"]["image_data"])  

    # Call the SageMaker endpoint
    response = sagemaker_runtime.invoke_endpoint(
        EndpointName=ENDPOINT,
        ContentType="image/png", 
        Body=image
    )

    # The response payload is a stream → read it
    result = response["Body"].read().decode("utf-8")

    # Return the prediction
    event["inferences"] = result
    return {
        "statusCode": 200,
        "body": json.dumps(event)
    }




import json

THRESHOLD = 0.85  # Adjust if needed

def lambda_handler(event, context):

    # If event is a string (as in your test input), convert it to dict
    if isinstance(event, str):
        event = json.loads(event)

    # Grab the inferences from the event
    inferences = event["inferences"]

    # Convert from string to actual list if needed
    if isinstance(inferences, str):
        inferences = json.loads(inferences)


    # Check if any values in our inferences are above THRESHOLD
    meets_threshold = any(float(x) > THRESHOLD for x in inferences)  # TODO filled

    # If our threshold is met, pass our data back out of the
    # Step Function, else, end the Step Function with an error
    if meets_threshold:
        pass
    else:
        raise Exception("THRESHOLD_CONFIDENCE_NOT_MET")

    return {
        'statusCode': 200,
        'body': json.dumps(event)
    }


