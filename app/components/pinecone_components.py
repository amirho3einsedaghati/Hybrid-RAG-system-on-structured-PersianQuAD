import os
from pinecone import Pinecone, ServerlessSpec


class PineconeComponents(object):
    def __init__(self, index_name:str=None, namespace:str=None):
        self.PINECONE_INDEX_NAME = index_name.lower()
        self.PINECONE_NAMESPACE = namespace

        self.pc = Pinecone(
            api_key=os.environ.get("PINECONE_API_KEY"),
            pool_threads=30
        )

    def create_pinecone_index(self):
        if not self.pc.has_index(self.PINECONE_INDEX_NAME):
            cloud = os.environ.get('PINECONE_CLOUD') or 'aws'
            region = os.environ.get('PINECONE_REGION') or 'us-east-1'
            spec = ServerlessSpec(cloud=cloud, region=region)

            return self.pc.create_index(
                name=self.PINECONE_INDEX_NAME,
                dimension=1024,
                metric = "dotproduct", # cosine similarity
                spec=spec
            )

    def delete_pinecone_index(self):
        if self.pc.has_index(self.PINECONE_INDEX_NAME):
            self.pc.delete_index(name=self.PINECONE_INDEX_NAME)

    def get_pinecone_instance(self):
        return self.pc

    def get_pinecone_indexes(self):
        return self.list_indexes()

    def get_pinecone_index_object(self):
        return self.pc.index(self.PINECONE_INDEX_NAME)

    def get_pinecone_index_stats(self):
        index = self.get_pinecone_index_object()
        return index.describe_index_stats()

    def create_pinecone_index_namespace(self):
        index = self.get_pinecone_index_object()
        return index.create_namespace(name=self.PINECONE_INDEX_NAME)

    def delete_pinecone_index_namespace(self):
        index = self.get_pinecone_index_object()
        return index.delete_namespace(name=self.PINECONE_INDEX_NAME)