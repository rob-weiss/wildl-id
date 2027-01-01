import unittest
from pathlib import Path

import yaml
from yaml.nodes import MappingNode, ScalarNode, SequenceNode


class CloudFormationLoader(yaml.SafeLoader):
    pass


def construct_cloudformation_tag(loader, tag_suffix, node):
    if isinstance(node, ScalarNode):
        value = loader.construct_scalar(node)
    elif isinstance(node, SequenceNode):
        value = loader.construct_sequence(node)
    elif isinstance(node, MappingNode):
        value = loader.construct_mapping(node)
    else:
        raise TypeError(f"Unsupported CloudFormation YAML node: {node!r}")
    return {f"Fn::{tag_suffix}": value}


CloudFormationLoader.add_multi_constructor("!", construct_cloudformation_tag)


class ThumbnailInfrastructureTests(unittest.TestCase):
    def test_cloudfront_reads_only_private_image_and_thumbnail_prefixes(self):
        template_path = (
            Path(__file__).resolve().parents[1] / "infra" / "images-stack.yaml"
        )
        template = yaml.load(
            template_path.read_text(encoding="utf-8"),
            Loader=CloudFormationLoader,
        )
        resources = template["Resources"]
        statements = resources["ImagesBucketPolicy"]["Properties"][
            "PolicyDocument"
        ]["Statement"]
        cloudfront_statement = next(
            statement
            for statement in statements
            if statement["Principal"] == {"Service": "cloudfront.amazonaws.com"}
        )
        resource_values = cloudfront_statement["Resource"]
        if not isinstance(resource_values, list):
            resource_values = [resource_values]
        prefixes = {
            resource["Fn::Sub"] if isinstance(resource, dict) else resource
            for resource in resource_values
        }

        self.assertEqual(
            prefixes,
            {
                "${ImagesBucket.Arn}/images/*",
                "${ImagesBucket.Arn}/thumbnails/*",
            },
        )
        self.assertEqual(cloudfront_statement["Action"], "s3:GetObject")
        self.assertEqual(
            cloudfront_statement["Condition"]["StringEquals"][
                "AWS:SourceArn"
            ]["Fn::Sub"],
            "arn:aws:cloudfront::${AWS::AccountId}:distribution/${ImagesDistribution}",
        )
        self.assertEqual(len(statements), 1)
        self.assertEqual(
            resources["ImagesBucket"]["Properties"][
                "PublicAccessBlockConfiguration"
            ],
            {
                "BlockPublicAcls": True,
                "BlockPublicPolicy": True,
                "IgnorePublicAcls": True,
                "RestrictPublicBuckets": True,
            },
        )

    def test_template_exposes_thumbnail_cloudfront_base_url(self):
        template_path = (
            Path(__file__).resolve().parents[1] / "infra" / "images-stack.yaml"
        )
        template = yaml.load(
            template_path.read_text(encoding="utf-8"),
            Loader=CloudFormationLoader,
        )

        self.assertEqual(
            template["Outputs"]
            .get("CloudFrontThumbnailBaseUrl", {})
            .get("Value", {})
            .get("Fn::Sub"),
            "https://${ImagesDistribution.DomainName}/thumbnails",
        )


if __name__ == "__main__":
    unittest.main()
